"""Exercise /init through the native tool loop and terminal edit reviews."""

import asyncio
import subprocess
from unittest.mock import AsyncMock

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script, setup_workspace
from wairu.repl.session import REPLSession


async def decline_in_avui(session, target, original):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size

    from wairu.tui.avui_app import WairuAvui

    backend = HeadlessBackend(HeadlessConfig(Size(100, 24)))
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())
    try:
        async with asyncio.timeout(8):
            while host.composer.tree is None:
                await asyncio.sleep(0.01)
            host.composer.set_text("/init")
            assert host.composer.submit()
            while host.pending is None or "+Run python -m unittest for tests." not in backend.plain_text():
                await asyncio.sleep(0.01)
            assert target.read_text() == original
            host.composer.set_text(f"/deny {host.decision_id}")
            assert host.composer.submit()
            await host.turn
    finally:
        host.app.stop(reason="test complete")
        await run


@pytest.mark.parametrize("allow", [True, False])
async def test_init_uses_the_checkout_root_and_reviews_the_edit(tmp_path, monkeypatch, capsys, allow):
    root = tmp_path / "checkout"
    nested = root / "package"
    nested.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    source = root / "README.md"
    source.write_text("Run python -m unittest to test the package.\n")
    target = root / "AGENTS.md"
    original = "Keep command examples in sync with README.md.\n"
    proposed = original + "Run python -m unittest for tests.\n"
    if not allow:
        target.write_text(original)

    class ProjectInit(Script):
        def answer(self, body):
            messages = body["messages"]
            if "Check workspace rules." in messages[-1]["content"]:
                assert "Workspace guidance from the current checkout" in messages[-1]["content"]
                assert "Run python -m unittest for tests." in messages[-1]["content"]
                return "Workspace rules loaded."
            feedback = [message["content"] for message in messages if message["role"] == "tool"]
            if not feedback:
                request = messages[-1]["content"]
                assert str(target) in request and "Analyze the checkout" in request
                return "inspect-readme", "read_file_lines", {"path": str(source), "limit": 1}
            if len(feedback) == 1:
                assert "Run python -m unittest" in feedback[0]
                return "update-agents", "patch_file", {
                    "path": str(target), "old_string": "" if allow else original, "new_string": proposed,
                }
            assert (target.read_text() == proposed) is allow
            return "Workspace instructions saved." if allow else "Workspace instruction edit declined."

    with replacement.serve(fixture := ProjectInit()) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="openai", name="openai",
                                 adapter="openai", model="gpt-4.1-mini")
        config.write_text(config.read_text() + "[wairu.project]\nscoped_instructions=true\n")
        monkeypatch.chdir(nested)
        session = REPLSession(config_path=config, provider="openai", model="gpt-4.1-mini", enable_tui=False,
                              engine="lite", record_turns=True)
        await session.initialize()
        try:
            await session.process_input("/init unexpected-argument")
            assert not fixture.requests
            if allow:
                review = AsyncMock(return_value="y")
                monkeypatch.setattr(session._prompt_session, "prompt_async", review)
                await session.process_input("/init")
                review.assert_awaited_once_with("Approve patch_file? [y/N] ")
                assert "+Run python -m unittest for tests." in capsys.readouterr().out
            else:
                await decline_in_avui(session, target, original)
            answer = "Workspace instructions saved." if allow else "Workspace instruction edit declined."
            assert session.get_transcript()[-1]["content"] == answer
            if allow:
                await session.process_input("Check workspace rules.")
                assert session.get_transcript()[-1]["content"] == "Workspace rules loaded."
        finally:
            await session.cleanup()

    assert target.read_text() == (proposed if allow else original)
    assert not (nested / "AGENTS.md").exists()
    assert not fixture.failures and len(fixture.requests) == (4 if allow else 3)
