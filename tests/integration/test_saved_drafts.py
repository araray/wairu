"""Park an unsent two-image draft, terminate its owner, and compose from either launcher."""

import json
import sys
from base64 import b64encode
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_recorded_darwin import _vision_profile
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.saved_drafts import ConversationDrafts


@pytest.mark.parametrize("source_launcher", ["wairu", "wairu-next"])
def test_park_unsent_draft_across_launchers(tmp_path, monkeypatch, source_launcher):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    caption = "Compare the parked samples.\nKeep the original order."
    png, gif = b"\x89PNG\r\n\x1a\nparked first sample", b"GIF89aparked second sample"
    encoded = [(media, b64encode(raw).decode()) for media, raw in (("image/png", png), ("image/gif", gif))]
    expected_urls = [f"data:{media};base64,{value}" for media, value in encoded]
    observed = []
    script = Script()
    response = "The parked draft arrived with both samples."

    def respond(body):
        messages = body["messages"]
        urls = [part["image_url"]["url"] for message in messages if isinstance(message["content"], list)
                for part in message["content"] if part["type"] == "image_url"]
        assert not urls or urls == expected_urls
        if urls:
            assert caption in json.dumps(messages, ensure_ascii=False).replace("\\n", "\n")
        observed.append(urls)
        if "strategic planning agent" in json.dumps(messages):
            return "1. Describe the two samples in the supplied order."
        return f"Final Answer: {response}"

    script.answer = respond
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    first, second = checkout / "first.png", checkout / "second.gif"
    first.write_bytes(png)
    second.write_bytes(gif)
    parent = "parking-session"
    destination = "wairu-next" if source_launcher == "wairu" else "wairu"

    with replacement.serve(script) as endpoint:
        env, profile = _vision_profile(tmp_path, endpoint)
        with profile.open("a") as stream:
            stream.write("\n[wairu.interactive]\nnext_motion=false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        drafts = ConversationDrafts(journal, str(checkout), parent, {})

        def terminal(launcher, session, log):
            args = [str(Path(sys.executable).with_name(launcher)), "--config", str(profile), "run", "--session", session,
                    "--engine", "darwin", "--record-turns", "--provider", "openai", "--model", "gpt-4o-mini"]
            if launcher == "wairu":
                args.append("--no-tui")
            return Peer(args, env, checkout, 70, tmp_path / log, dimensions=(24, 80), screen=launcher == "wairu-next")

        with terminal(source_launcher, parent, "park.log") as peer:
            peer.terminal(b"Enter sends" if peer.screen else b"wairu [parking-session]>")
            peer.send(b"/image first.png\r")
            if peer.screen:
                peer.visible("1 staged image")
            else:
                peer.terminal(b"Attached first.png")
            peer.send(b"/image second.gif\r")
            if peer.screen:
                peer.visible("2 staged images")
            else:
                peer.terminal(b"Attached second.gif")
            peer.send(b"\x1b[200~" + caption.encode() + b"\x1b[201~")
            peer.send(b"\x1bz")
            if peer.screen:
                peer.visible("/draft save -", "Keep the original order.")
            else:
                peer.terminal(b"/draft save -")
            assert not observed and drafts.list("") == []
            peer.send(b"\r")
            peer.terminal(b"Saved draft")
            [row] = drafts.list("")
            name = row["name"]
            saved = drafts.restore(name)
            assert saved.text == caption
            assert list(saved.images) == [{"media_type": media, "data": data} for media, data in encoded]
            peer.kill()

        first.unlink()
        second.unlink()
        with terminal(destination, "another-session", "other.log") as peer:
            peer.terminal(b"Enter sends" if peer.screen else b"wairu [another-session]>")
            peer.send(f"/draft restore {name}\r".encode())
            peer.terminal(b"unavailable in this")
        with terminal(destination, parent, "restore.log") as peer:
            peer.terminal(b"Enter sends" if peer.screen else b"wairu [parking-session]>")
            peer.send(f"/draft list {name[:6]}\r".encode())
            peer.terminal(b"Saved drafts")
            peer.terminal(name.encode())
            peer.send(f"/draft restore {name}\r".encode())
            peer.terminal(b"Restored draft")
            if peer.screen:
                peer.send(b"\x1bv")
                peer.visible("FAROL", "Keep the original order.", "2 staged images")
            else:
                peer.terminal(b"Keep the original order.")
            assert not observed and drafts.restore(name) == saved
            peer.send(b"\r")
            assert peer.terminal(response.encode(), b"Agent error:") == response.encode(), script.failures
            assert any(urls == expected_urls for urls in observed)
            if peer.screen:
                peer.terminal(b"turn 1")
            peer.send(f"/draft drop {name}\r".encode())
            kept = "Command kept · Enter runs it".encode()
            if peer.terminal(b"Dropped draft", kept) == kept:
                peer.send(b"\r")
                peer.terminal(b"Dropped draft")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=12) == 0
        assert not drafts.list("") and not script.failures
    for log in (tmp_path / "park.log", tmp_path / "restore.log", tmp_path / "other.log"):
        assert all(data.encode() not in log.read_bytes() for _, data in encoded)
