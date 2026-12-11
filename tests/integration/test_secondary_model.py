"""Exercise the independent worker default through the installed terminal and provider requests."""

import json
import sys
from pathlib import Path

import pytest

from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("profile", ["ordinary", "recorded", "guarded"])
def test_secondary_model_routes_new_workers_and_survives_pending_approval(tmp_path, monkeypatch, profile):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import FINAL, ITEMS, PROMPT, Peer, SwarmScript

    class WorkerModel(SwarmScript):
        def answer_parent(self, messages, tools):
            if self.requests[-1]["path"] != "/v1/chat/completions":
                raise ValueError("The parent request switched to the worker endpoint")
            return super().answer_parent(messages, tools)

        def answer_worker(self, path, messages, tools):
            if self.requests[-1]["path"] != "/review/v1/chat/completions":
                raise ValueError("The fresh worker did not use its independent route")
            return super().answer_worker(path, messages, tools)

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    script = WorkerModel("wairu", 50, "fresh")
    recorded = profile != "ordinary"
    guarded = profile == "guarded"
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(
                f'\n[providers.review-fast]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                f'base_url="{endpoint}/review/v1"\ndefault_model="{fixture.MODEL}"\nthinking="disabled"\n'
            )
        prefix = ["--config", str(config)]
        terminal = [*prefix, "run", "--engine", "lite", "--tui-backend", "avui",
                    "--provider", "deepseek", "--model", fixture.MODEL]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def cli(*args):
            code, expired, output, error = fixture.invoke(entry, [*prefix, *args], env, workspace, 35)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def tty(label, *args):
            return Peer([str(entry), *terminal, *args], env, workspace, 60, tmp_path / f"{label}.log")

        launch = ["--session", "owner"]
        if recorded:
            launch.append("--record-turns")
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "768")["budget_id"]
            launch.extend(("--budget", budget))

        def settle(peer):
            peer.send(b"/allow 1\r")
            peer.terminal(FINAL.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        select = f"/secondary-model review-fast:{fixture.MODEL} --effort max\r".encode()
        expected = f"Default worker route · review-fast:{fixture.MODEL} · effort max".encode()
        if not recorded:
            with tty("select", *launch) as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/swarm on --route deepseek:{fixture.MODEL}\r".encode())
                peer.terminal(b"Local swarm on.")
                peer.send(select)
                peer.terminal(b"current swarm grants exclude this route")
                peer.send(b"/swarm on\r")
                peer.terminal(b"Local swarm on.")
                peer.send(select)
                peer.terminal(f"Default worker route · review-fast:{fixture.MODEL}".encode())
                peer.send(b"/secondary-model default\r")
                peer.terminal("Default worker route · inherited routing".encode())
                peer.send(select)
                peer.terminal(expected)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            original = config.read_text()
            config.write_text(original.replace("/review/v1", "/changed/v1"))
            with tty("worker-moved", *launch) as peer:
                peer.terminal(b"saved worker provider configuration changed")
                peer.terminal(b"Enter sends")
                peer.send(b"/secondary-model show\r")
                peer.terminal("Default worker route · inherited routing".encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            config.write_text(original)
            assert not script.requests

        with tty("initial", *launch) as peer:
            peer.terminal(b"Enter sends")
            peer.send(select if recorded else b"/secondary-model show\r")
            peer.terminal(expected)
            if not recorded:
                peer.send(f"/swarm on --route review-fast:{fixture.MODEL}?effort=max\r".encode())
                peer.terminal(b"Local swarm on.")
            peer.send(b"/model show\r")
            peer.terminal(f"Current route · deepseek:{fixture.MODEL}".encode())
            prompt = f"/swarm {PROMPT}" if recorded else PROMPT
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1
            if recorded:
                peer.kill()
            else:
                settle(peer)

        if recorded:
            [turn] = cli("turn", "list")
            [event] = journal.events(str(workspace), "coding", turn["id"], limit=1)
            admitted = event["body"]["swarm_scope"]["worker_default"]
            assert admitted["instance"] == "review-fast" and admitted["grant"] == f"review-fast/{fixture.MODEL}?effort=max"
            assert bool(admitted.get("destination_revision")) is guarded
            if guarded:
                original = config.read_text()
                config.write_text(original.replace("/review/v1", "/changed/v1"))
                with tty("changed", "--resume-turn", turn["id"]) as peer:
                    peer.terminal(b"default worker route changed after admission")
                config.write_text(original)
            with tty("recovered", "--resume-turn", turn["id"]) as peer:
                peer.terminal(b"/allow 1")
                assert len(script.requests) == 1
                settle(peer)

        [row] = cli("swarm", "list")
        roster = cli("swarm", "status", row["id"])
        assert roster["state"] == "completed"
        assert [member["requested_route"]["instance"] for member in roster["members"]] == ["review-fast"] * len(ITEMS)
        assert all(member["requested_route"]["grant"].endswith("?effort=max") for member in roster["members"])
        for request in script.requests:
            body = request["body"]
            if request["path"].startswith("/review/"):
                assert body.get("reasoning_effort") == "max" and body["thinking"] == {"type": "enabled"}
            else:
                assert "reasoning_effort" not in body
        assert len(script.requests) == 8 and not script.failures
