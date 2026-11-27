"""Recover named worker profiles with their original roles and routes."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import wairu
from wairu.sessions.journal import SessionJournal

REGRESSION = "wairu/subagents/roles/regression"
RECOVERY = "wairu/subagents/roles/recovery"
EXPLORE = "wairu/subagents/roles/explore"
PLAN = "wairu/subagents/roles/plan"


def test_swarm_preset_browser_lists_valid_and_unavailable_options():
    from wairu.sessions.swarm_presets import browse_swarm_presets, resolve_swarm_preset

    settings = {"presets": {
        "offline": {"workers": {"reviewer": {}}},
        "audit": {"workers": {"reviewer": {"route": "openrouter/thinkingmachines/inkling-2-mini"}}},
    }}
    valid, invalid = browse_swarm_presets(settings, runtime=None)
    assert valid == ("audit", resolve_swarm_preset(settings, None, "audit"), "")
    assert invalid[:2] == ("offline", None) and "configured" in invalid[2]
    saved = valid[1]
    settings["presets"]["audit"]["workers"]["reviewer"]["route"] = "openrouter:thinkingmachines/inkling-2-mini"
    assert resolve_swarm_preset(settings, None, f"audit@{saved['sha256']}") == saved


async def test_classic_swarm_picker_grants_the_exact_explorer_role(monkeypatch, capsys):
    from wairu.repl.commands import REPLCommandHandler
    from wairu.repl.swarm_picker import inspect_swarm_choices
    from wairu.sessions.swarm_roles import bind_worker, worker_info

    def inspect(selector=None, *, index_reader=None):
        reader = SimpleNamespace(name="read_file_lines", rune_id="wairu/plugins/files/read_file_lines")
        return worker_info(None, selector, scoped=[(reader, None)])

    swarm = SimpleNamespace(runtime=None, inspect_roles=inspect, enabled=False, budget_id=None, allow_fork=False)
    applied = []

    def enable(enabled, **options):
        swarm.enabled = enabled
        applied.append(options)

    swarm.set_enabled = enable
    session = SimpleNamespace(
        _swarm=swarm, active_engine="lite", _wairu_config_section=lambda name: {},
    )
    catalog, options = inspect_swarm_choices(session, "--member-timeout 20")
    number, selected = next((str(index), row) for index, row in enumerate(catalog, 1) if EXPLORE in row.label)
    assert any(PLAN in row.label and not row.problem for row in catalog)
    assert "Code explorer" in selected.label and not applied

    async def choose(prompt):
        return number

    monkeypatch.setattr("prompt_toolkit.PromptSession", lambda: SimpleNamespace(prompt_async=choose))
    assert await REPLCommandHandler(session).handle("/swarm pick --member-timeout 20")
    expected = f"{EXPLORE}@{bind_worker(None, EXPLORE).sha256}"
    assert applied == [{"allow_fork": False, "budget_id": None, "roles": [expected], "member_timeout_seconds": 20}]
    assert "Local swarm on." in capsys.readouterr().out
    assert options == ("--member-timeout", "20")


@pytest.mark.parametrize("guarded", [False, True], ids=["default-buffered", "mixed-guarded"])
def test_swarm_preset_pins_role_and_route_through_pending_approval(tmp_path, monkeypatch, guarded):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import FINAL, ITEMS, PROMPT, Peer, SwarmScript, exchange

    names = (["recovery", "regression", "regression"] if guarded else ["regression"] * len(ITEMS))
    assigned = dict(zip(ITEMS, names, strict=True))
    specialist = EXPLORE if guarded else REGRESSION

    class NamedReviews(SwarmScript):
        def answer_parent(self, messages, tools):
            answer = super().answer_parent(messages, tools)
            if isinstance(answer, tuple):
                if guarded:
                    answer[2]["member_workers"] = names
            else:
                aggregate = json.loads(exchange(messages, "q06_delegate", "agent_swarm"))
                if [member["worker_profile"] for member in aggregate["members"]] != names:
                    raise ValueError("Native feedback lost its named worker assignments")
            return answer

        def answer(self, body):
            if body["messages"][-1]["content"] == PROMPT:
                [tool] = [item["function"] for item in body["tools"] if item["function"]["name"] == "agent_swarm"]
                props = tool["parameters"]["properties"]
                if props["worker"]["enum"] != ["regression", "recovery"] or props["member_workers"]["items"]["enum"] != props["worker"]["enum"]:
                    raise ValueError("Native request lost its named worker profiles")
                if {"role", "member_roles", "model", "member_models"} & props.keys():
                    raise ValueError("Named profiles exposed independent model or role overrides")
            return super().answer(body)

        def answer_worker(self, path, messages, advertised):
            system = next(row["content"] for row in messages if row["role"] == "system")
            route = self.requests[-1]["path"]
            if assigned[path] == "regression":
                instructions = "Trace the assigned behavior" if guarded else "Trace the changed behavior"
                if instructions not in system or route != "/regression/v1/chat/completions":
                    raise ValueError("Specialist did not use its admitted system and route")
                if guarded and advertised != {"glob", "grep", "read_file_lines"}:
                    raise ValueError(f"Explorer received a different reader catalog: {advertised}")
            elif "Follow one interrupted operation" not in system or route != "/v1/chat/completions":
                raise ValueError("Recovery worker did not use its admitted system and route")
            elif "read_file" not in advertised:
                raise ValueError("The unrestricted recovery role lost an admitted reader")
            return super().answer_worker(path, messages, advertised)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    script = NamedReviews("wairu", 55, "fresh")
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        path = tmp_path / "wairu.toml"
        with path.open("a") as config:
            config.write(
                f'\n[providers.review-fast]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                f'base_url="{endpoint}/regression/v1"\ndefault_model="{fixture.MODEL}"\nthinking="disabled"\n'
                '\n[wairu.swarm.presets.audit]\ndefault="regression"\n'
                f'[wairu.swarm.presets.audit.workers.regression]\nroute="review-fast/{fixture.MODEL}"\nrole="{specialist}"\n'
                f'[wairu.swarm.presets.audit.workers.recovery]\nroute="deepseek/{fixture.MODEL}"\nrole="{RECOVERY}"\n'
            )
        prefix = ["-c", "from wairu.cli.main import main; main()", "--config", str(path)]
        terminal = ["run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def cli(*args):
            code, expired, output, error = fixture.invoke(sys.executable, [*prefix, *args], env, workspace, 30)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def tty(label, *args):
            return Peer([sys.executable, *prefix, *args], env, workspace, 60, tmp_path / f"{label}.log")

        [preset] = cli("swarm", "presets", "audit")
        assert preset["workers"][0]["role"].startswith(specialist + "@")
        selector = f"audit@{preset['sha256']}"
        options = ""
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "768")["budget_id"]
            options = f" --budget {budget}"
        with tty("initial", *terminal, "--record-turns", "--session", "owner") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/swarm pick{options}\r".encode())
            peer.terminal(b"Choose foreground swarm workers")
            peer.send(b"\x1b[B")
            peer.terminal(b"regression (default)")
            peer.send(b"\r")
            peer.terminal(b"Local swarm on.")
            assert script.requests == []
            peer.send(PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1 and cli("swarm", "list") == []
            peer.kill()
        [turn] = cli("turn", "list")
        [event] = journal.events(str(workspace), "coding", turn["id"], limit=1)
        scope = event["body"]["swarm_scope"]
        assert scope["worker_preset"] == preset
        assert scope["worker_preset_routes"][0]["instance"] == "review-fast"
        updated = path.read_text().replace('default="regression"', 'default="recovery"')
        if guarded:
            assert scope["worker_preset_routes"][0]["destination_revision"]
            path.write_text(updated.replace("/regression/v1", "/changed/v1"))
            with tty("changed-destination", *terminal, "--resume-turn", turn["id"]) as peer:
                peer.terminal(b"configured routes changed after admission")
            assert len(script.requests) == 1 and cli("swarm", "list") == []
        path.write_text(updated)
        with tty("recovered", *terminal, "--resume-turn", turn["id"]) as peer:
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1
            peer.send(b"/allow 1\r")
            peer.terminal(FINAL.encode())
            # The answer streams before recovery releases the temporary swarm grant.
            peer.terminal(b"tokens: in")
            peer.send(b"/swarm status\r")
            peer.terminal(b"Local swarm off.")
            peer.send(f"/swarm on --preset {selector}{options}\r".encode())
            peer.terminal(b"Swarm preset changed since inspection")
        assert len(script.requests) == 8 and not script.failures
        [batch] = cli("swarm", "list")
        roster = cli("swarm", "status", batch["id"])
        assert roster["state"] == "completed" and roster["worker_preset"] == preset
        assert [member["worker_profile"] for member in roster["members"]] == names
        assert [member["role"]["id"] for member in roster["members"]] == [
            RECOVERY if name == "recovery" else specialist for name in names
        ]
        if guarded:
            assert "reader_tools" not in roster["members"][0]["role"]
            for member in roster["members"][1:]:
                assert set(member["role"]["reader_tools"]) == {"glob", "grep", "read_file_lines"}
        with tty("attached", "swarm", "attach", batch["id"]) as peer:
            peer.terminal(b"Worker preset audit")
