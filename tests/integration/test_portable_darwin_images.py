"""Transfer saved Darwin images between independent workspaces and restage exact bytes."""

import json
import sys
import time
from base64 import b64encode
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke
from tests.integration.test_repl_recorded_darwin import _vision_profile
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import SessionJournal
from wairu.sessions.portable import DIALOGUE_IMAGE_SCHEMA, MIXED_SCHEMA


@pytest.mark.parametrize("source_launcher", ["wairu", "wairu-next"])
def test_darwin_images_transfer_and_stage_on_explicit_request(tmp_path, monkeypatch, source_launcher):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    png = b"\x89PNG\r\n\x1a\nsaved portable screenshot"
    gif = b"GIF89asecond attachment for the receipt"
    images = [{"media_type": media, "data": b64encode(raw).decode()}
              for media, raw in (("image/png", png), ("image/gif", gif))]
    sources = [f"data:{image['media_type']};base64,{image['data']}" for image in images]
    parent = "vision-diary"
    caption = "Describe the original samples."
    first_answer = "The saved visual review describes two samples."
    plain_answer = "The text history describes two samples."
    restored_answer = "The two restored samples are visible."
    provider = Script()
    phase = "source"
    sent_images = {key: [] for key in ("source", "plain", "restaged")}

    def respond(body):
        parts = [part for message in body["messages"] if isinstance(message["content"], list)
                 for part in message["content"] if part["type"] == "image_url"]
        urls = [part["image_url"]["url"] for part in parts]
        sent_images[phase].append(urls)
        assert not urls or urls == sources
        if phase == "plain":
            assert not urls and first_answer in json.dumps(body["messages"])
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Report the available evidence."
        answer = {"source": first_answer, "plain": plain_answer, "restaged": restored_answer}[phase]
        return f"Final Answer: {answer}"

    provider.answer = respond

    with replacement.serve(provider) as endpoint:
        def workspace(name):
            root = tmp_path / name
            root.mkdir()
            checkout = root / "checkout"
            checkout.mkdir()
            env, profile = _vision_profile(root, endpoint)
            with profile.open("a") as stream:
                stream.write("\n[wairu.interactive]\nnext_motion=false\n")
            return checkout, env, profile, SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def cli(home, *args, succeeds=True):
            checkout, env, profile, _ = home
            result = invoke(checkout, env, profile, "session", *map(str, args))
            if succeeds:
                assert result.returncode == 0, result.stdout + result.stderr
                return json.loads(result.stdout)
            assert result.returncode != 0
            return result.stderr

        def terminal(home, launcher, session, log):
            checkout, env, profile, _ = home
            flags = [str(Path(sys.executable).with_name(launcher)), "--config", str(profile), "run", "--session", session,
                     "--engine", "darwin", "--record-turns", "--provider", "openai", "--model", "gpt-4o-mini"]
            if launcher == "wairu":
                flags.append("--no-tui")
            return Peer(flags, env, checkout, 100, tmp_path / log, dimensions=(24, 80), screen=launcher == "wairu-next")

        def command(peer, text, *markers):
            peer.send(f"{text}\r".encode())
            kept = "Command kept · Enter runs it".encode()
            if peer.terminal(*markers, kept) == kept:
                peer.send(b"\r")
                peer.terminal(*markers)

        def settled(home, session, answer):
            checkout, _, _, journal = home
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                rows = read_dialogue(journal, str(checkout), session, limit=1)
                if rows and rows[0]["response"] == answer:
                    return rows[0]["turn_id"]
                time.sleep(.025)
            pytest.fail(f"The Darwin reply did not settle: {answer}")

        source = workspace("source")
        first_file = source[0] / "first.png"
        second_file = source[0] / "second.gif"
        first_file.write_bytes(png)
        second_file.write_bytes(gif)
        archive, text_archive = tmp_path / "images.json", tmp_path / "text.json"
        with terminal(source, source_launcher, parent, "source.log") as peer:
            peer.terminal(b"Enter sends" if peer.screen else b"wairu [vision-diary]>")
            command(peer, "/image first.png", b"Attached first.png", b"1 staged image", b"Image staged")
            command(peer, f"/image second.gif {caption}", first_answer.encode())
            turn = settled(source, parent, first_answer)
            first_file.unlink()
            second_file.unlink()
            command(peer, "/image-ref list", f"{turn}/2".encode())
            count = len(provider.requests)
            command(peer, f'/session export --include-images "{archive}"', b"saved dialogue images")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert len(provider.requests) == count
        assert sources in sent_images["source"]
        assert cli(source, "export", parent, text_archive)["schema"] == MIXED_SCHEMA
        assert "images" not in json.loads(text_archive.read_bytes())["dialogue"][0]
        payload = json.loads(archive.read_bytes())
        assert payload["schema"] == DIALOGUE_IMAGE_SCHEMA and payload["dialogue"][0]["images"] == images
        assert payload["chat"]["messages"] == []
        if source_launcher == "wairu":
            branch = cli(source, "fork", turn, "--name", "Visual branch")["session_id"]
            branch_archive = tmp_path / "branch images.json"
            cli(source, "export", branch, branch_archive, "--include-images")
            assert json.loads(branch_archive.read_bytes())["dialogue"] == payload["dialogue"]

        copy = workspace("destination")
        inspected = cli(copy, "inspect", archive)
        assert inspected["dialogue_images"] == 2 and inspected["messages"] == 0
        imported = cli(copy, "import", archive)
        child = imported["session_id"]
        assert cli(copy, "import", archive) == {**imported, "reused": True}
        reexport = tmp_path / "reexport.json"
        cli(copy, "export", child, reexport, "--include-images")
        assert json.loads(reexport.read_bytes())["dialogue"] == payload["dialogue"]

        # The archive is independent, and a changed source image blocks a new private export.
        with source[3].transaction(write=True) as db:
            db.execute("UPDATE darwin_editor_images SET data=? WHERE stream=? AND ordinal=0", (b"x" * len(png), turn))
        changed = tmp_path / "changed.json"
        assert "saved Darwin image bytes changed" in cli(source, "export", parent, changed, "--include-images", succeeds=False)
        assert not changed.exists() and len(provider.requests) == count

        other = "wairu-next" if source_launcher == "wairu" else "wairu"
        with terminal(copy, other, child, "destination.log") as peer:
            peer.terminal(b"Enter sends" if peer.screen else b"wairu [")
            assert len(provider.requests) == count
            phase = "plain"
            command(peer, "What did the saved text say?", plain_answer.encode())
            settled(copy, child, plain_answer)
            count = len(provider.requests)
            reference = f"archive:{child}:1"
            command(peer, "/image-ref list", f"{reference}/2".encode())
            for ordinal in (1, 2):
                attach = f"/image-ref {reference}/{ordinal}"
                if peer.screen is not None:
                    peer.send(f"{attach}\r".encode())
                    peer.visible(f"{ordinal} staged image")
                else:
                    command(peer, attach, b"Queued saved image")
            assert len(provider.requests) == count
            phase = "restaged"
            restaged_prompt = "Describe both restored samples."
            if peer.screen is not None:
                peer.send(restaged_prompt.encode() + b"\x1bv")
                peer.visible("FAROL", restaged_prompt, "2 staged images")
                assert len(provider.requests) == count
                command(peer, "", restored_answer.encode())
            else:
                command(peer, restaged_prompt, restored_answer.encode())
            settled(copy, child, restored_answer)
            count = len(provider.requests)
            invalid = f"/image-ref {turn}/1"
            command(peer, invalid, b"unavailable in the current")
            assert len(provider.requests) == count
            if peer.screen is not None:
                peer.visible(invalid, "unavailable in the current conversation")
                peer.kill()
            else:
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0

        assert not provider.failures and sent_images["plain"] and not any(sent_images["plain"])
        assert sources in sent_images["restaged"]
        exported = tmp_path / "redacted.json"
        cli(copy, "export", child, exported, "--redacted")
        assert first_answer in exported.read_text() and all(image["data"] not in exported.read_text() for image in images)
        for log in (tmp_path / "source.log", tmp_path / "destination.log"):
            assert all(image["data"].encode() not in log.read_bytes() for image in images)
