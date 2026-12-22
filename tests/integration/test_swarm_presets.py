"""Recover named worker profiles with their original roles and routes."""

import json
import subprocess
import sys
import time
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


@pytest.mark.parametrize("guarded", [False, True, "owner-memory", "owner-memory-no-notice"],
                         ids=["default-buffered", "mixed-guarded", "owner-memory", "owner-memory-no-notice"])
def test_swarm_preset_pins_role_and_route_through_pending_approval(tmp_path, monkeypatch, guarded):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import BETA, FINAL, ITEMS, PROMPT, TEMPLATE, Peer, SwarmScript, exchange

    private = isinstance(guarded, str)
    notice = guarded == "owner-memory"
    if private:
        pytest.importorskip("semantiscan.memory.persona")
    marker = "VERMILION-DOVE-502"
    no_lessons = "No owner-taught lessons were supplied for your assignment."
    followup = "Confirm the worker choices available for the next assignment."
    names = (["recovery", "regression", "regression"] if guarded else ["regression"] * len(ITEMS))
    assigned = dict(zip(ITEMS, names, strict=True))
    specialist = EXPLORE if guarded else REGRESSION

    class NamedReviews(SwarmScript):
        worker_barrier_seconds = 35

        def answer_parent(self, messages, tools):
            if private and self.parent:
                aggregate = json.loads(exchange(messages, "q06_delegate", "agent_swarm"))
                assert aggregate == {
                    "batch_id": aggregate["batch_id"], "generation": 1, "ok": True, "status": "owner_review",
                }
                assert marker not in json.dumps(messages)
                assert no_lessons not in json.dumps(messages)
                return FINAL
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
            if body["messages"][-1]["content"] == followup:
                swarm_tools = [item["function"] for item in body.get("tools", ())
                               if item["function"]["name"] == "agent_swarm"]
                if private:
                    assert swarm_tools == []
                else:
                    [swarm] = swarm_tools
                    assert swarm["parameters"]["properties"]["worker"]["description"].endswith("The default is recovery.")
                return "CURRENT_PRESET_VERIFIED"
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
            answer = super().answer_worker(path, messages, advertised)
            if private:
                wire = json.dumps(messages)
                assert (marker in wire) is (assigned[path] == "regression")
                latest = next(message["content"] for message in reversed(messages) if message["role"] == "user")
                assert (no_lessons in latest) is (notice and assigned[path] == "recovery")
                assert "send_peer_message" not in advertised and "agent_swarm" not in advertised
                if assigned[path] == "regression" and isinstance(answer, str):
                    return answer.replace("GOAL_COMPLETE", f"{marker}\nGOAL_COMPLETE")
            return answer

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
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        selector_role, memory_config = specialist, ""
        if private:
            from grimoire.personas import PersonaDraft

            from wairu.integrations.grimoire_runtime import build_grimoire_runtime
            from wairu.sessions.coordination_roles import persona_catalog
            from wairu.sessions.participant_memory import (
                create_participant_memory,
                owner_participant_memory,
            )
            from wairu.sessions.swarm_roles import SCOPED_REVIEW

            pack = tmp_path / "roles"
            catalog = persona_catalog(build_grimoire_runtime({"user_repo_path": str(pack)}))
            persona = catalog.publish_persona(PersonaDraft.model_validate({
                "display_name": "Memory explorer",
                "modes": [{"purpose": "swarm_worker", "role_id": specialist, "output": SCOPED_REVIEW}],
            }), operation_id="publish")
            selector_role = f"persona:{persona.persona_id}@{persona.sha256}"
            monkeypatch.setenv("HOME", env["HOME"])
            with journal.transaction(write=True) as db:
                memory = create_participant_memory(
                    db, str(workspace), {"id": persona.persona_id, "origin": catalog.origin},
                )
                lesson = owner_participant_memory(db, str(workspace), memory).change(
                    "teach", operation="teach", text=f"Review audit item findings using reference {marker}.",
                )
            memory_config = (
                f'\n[wairu.swarm.presets.audit.workers.regression.memory]\nspace="{memory}"\n'
                f'[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n'
            )
            if not notice:
                memory_config += '\n[wairu.subagents]\nmemory_absence_notice = false\n'
        with path.open("a") as config:
            config.write(
                f'\n[providers.review-fast]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                f'base_url="{endpoint}/regression/v1"\ndefault_model="{fixture.MODEL}"\nthinking="disabled"\n'
                '\n[wairu.swarm.presets.audit]\ndefault="regression"\n'
                f'[wairu.swarm.presets.audit.workers.regression]\nroute="review-fast/{fixture.MODEL}"\nrole="{selector_role}"\n'
                f'[wairu.swarm.presets.audit.workers.recovery]\nroute="deepseek/{fixture.MODEL}"\nrole="{RECOVERY}"\n'
                + memory_config
            )
        prefix = ["-c", "from wairu.cli.main import main; main()", "--config", str(path)]
        terminal = ["run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]

        def cli(*args):
            code, expired, output, error = fixture.invoke(sys.executable, [*prefix, *args], env, workspace, 30)
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def tty(label, *args):
            return Peer([sys.executable, *prefix, *args], env, workspace, 165, tmp_path / f"{label}.log")

        [preset] = cli("swarm", "presets", "audit")
        assert preset["workers"][0]["role"].partition("@")[0] == selector_role.partition("@")[0]
        selector = f"audit@{preset['sha256']}"
        if private:
            task = TEMPLATE.replace("{{item}}", BETA)
            preview = cli("swarm", "preview-memory", selector, task)
            assert preview["worker"] == "regression" and preview["preset_sha256"] == preset["sha256"]
            selected = preview["memory"]["selected"]
            assert selected == [{"id": lesson.id, "revision": lesson.revision}]
            assert marker not in json.dumps(preview) and memory not in json.dumps(preview)
            assert script.requests == [] and cli("swarm", "list") == []
        options = ""
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "768")["budget_id"]
            options = f" --budget {budget}"
        with tty("initial", *terminal, "--record-turns", "--session", "owner") as peer:
            peer.terminal(b"Enter sends")
            if private:
                peer.send(f'/swarm preview-memory audit "{task}" --worker regression\r'.encode())
                peer.terminal(lesson.id.encode())
                assert script.requests == []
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
        assert set(scope["worker_role_bindings"]) == {worker["role"] for worker in preset["workers"]}
        assert scope["worker_preset_routes"][0]["instance"] == "review-fast"
        updated = path.read_text().replace('default="regression"', 'default="recovery"')
        if guarded:
            assert scope["worker_preset_routes"][0]["destination_revision"]
            path.write_text(updated.replace("/regression/v1", "/changed/v1"))
            with tty("changed-destination", *terminal, "--resume-turn", turn["id"]) as peer:
                peer.terminal(b"configured routes changed after admission")
            assert len(script.requests) == 1 and cli("swarm", "list") == []
        path.write_text(updated)
        trace_dir = tmp_path / "worker-traces"
        trace = ("--trace-dir", str(trace_dir), "--trace-context", "--trace-worker-http-bodies", "1") if private else ()
        with tty("recovered", *terminal, "--record-turns", "--session", "owner", *trace) as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/swarm on --preset audit{options}\r".encode())
            peer.terminal(b"Worker preset audit (default recovery).")
            if private:
                retired = catalog.publish_persona(
                    None, operation_id="retire", persona_id=persona.persona_id,
                    expected_sha256=persona.sha256, retire=True,
                )
                assert retired.retired
            if guarded and not private:
                peer.send(b"/recovery pick\r")
                peer.terminal(b"Resume saved turn")
                peer.send(b"\r")
            else:
                peer.send(b"/resume-turn\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1
            peer.send(b"/allow 1\r")
            peer.terminal(FINAL.encode())
            if private:
                peer.terminal(b"The active Swarm grant could not be kept.")
            else:
                peer.terminal(b"Swarm grant kept for future turns.")
            peer.send(b"/swarm status\r")
            assert peer.terminal(b"Local swarm off.", b"Worker preset audit (default recovery).") == (
                b"Local swarm off." if private else b"Worker preset audit (default recovery)."
            )
            peer.send(f"/swarm on --preset {selector}{options}\r".encode())
            peer.terminal(b"Cannot bind worker role" if private else b"Swarm preset changed since inspection")
            peer.send((followup + "\r").encode())
            peer.terminal(b"CURRENT_PRESET_VERIFIED")
            [fresh] = [row for row in journal.streams(str(workspace), "coding") if row["id"] != turn["id"]]
            while not any(event["kind"] == "turn.closed" for event in journal.replay(str(workspace), "coding", fresh["id"])):
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.05)
        assert len(script.requests) == 9 and not script.failures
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
        if private:
            from wairu.sessions.swarm_view import decode_worker_result_page, read_worker_comparison
            from wairu.sessions.trace_worker_inputs import WORKER_PREPARED_MEMORY

            [opened] = journal.events(str(workspace), "swarm", roster["batch_id"], limit=1)
            policy = opened["body"]["policy"]
            assert opened["body"].get("memory_absence_notice") == (1 if notice else None)
            assert policy["memory_workspace"] == str(workspace)
            assert all(roots == [str(workspace)] for roots in policy["readers"].values())
            private_members = roster["members"][1:]
            assert all(row["results_audience"] == "owner" and "transcript" not in row["result"] for row in private_members)
            assert all(marker in row["result"]["summary"] for row in private_members)
            shared, protected = (report.page for report in read_worker_comparison(
                journal, str(workspace), batch["id"], "1", "2",
            ))
            assert not shared.owner_only and marker not in shared.quote()
            record = protected.record()
            assert record["results_audience"] == "owner" and marker in protected.display_text
            decoded = decode_worker_result_page(record, protected.ref, protected.number)
            assert decoded == protected
            with pytest.raises(ValueError, match="Owner-only findings"):
                decoded.quote()
            with pytest.raises(ValueError, match="invalid worker result audience"):
                decode_worker_result_page({**record, "results_audience": "shared"}, protected.ref, protected.number)
            assert [[{"id": pin["id"], "revision": pin["revision"]} for pin in row["memory_selection"]]
                    for row in private_members] == [selected, selected]
            stored = journal.events(str(workspace), "coding", turn["id"])
            assert marker not in json.dumps(stored)
            timeline = cli("swarm", "timeline", batch["id"])
            assert len(timeline["captures"]) == 3
            assert marker not in json.dumps(timeline)
            starts = []
            for event in timeline["worker_events"]:
                if event["kind"] != "attempt.started":
                    continue
                [observed] = event["observed_in"]
                [route] = observed["routes"]
                prepared = route["prepared_inputs"]
                if event["member"] == 1:
                    assert "private_memory" not in prepared
                else:
                    assert prepared["private_memory"] == {
                        "selected_count": 1, "at_adapter": "confirmed",
                        "adapter_lessons": {"state": "observed", "prepared_count": 1, "unadmitted_count": 0,
                                            "positions": [], "lessons": [{"status": "matched", "position": 1}]},
                    }
                starts.append(event["member"])
            assert sorted(starts) == [1, 1, 2, 2, 3, 3]
            for ordinal in (2, 3):
                [capture] = trace_dir.glob(f"swarm-{batch['id']}-{ordinal}-*.jsonl")
                text = capture.read_text()
                digest = roster["members"][ordinal - 1]["memory_selection"][0]["sha256"]
                assert all(secret not in text for secret in (
                    marker, lesson.id, memory, digest, "context_manifest", "http_bodies", "http_observation",
                ))
                rows = [json.loads(line) for line in text.splitlines()]
                assert not any(row["kind"] == "provider.transport" for row in rows)
                assert sum("worker_memory_count" in row for row in rows) == 2
                assert sum(WORKER_PREPARED_MEMORY in row for row in rows) == 2
                export = tmp_path / f"worker-{ordinal}.shareable.jsonl"
                cli("trace", "export", str(capture), "--output", str(export))
                assert all(field not in export.read_text() for field in ("worker_memory_count", WORKER_PREPARED_MEMORY))
            if notice:
                from tests.unit.test_avui_app import run_terminal_case

                inspect = f"/swarm timeline {batch['id']} --member 2"
                classic = Path(sys.executable).with_name("wairu")
                profile_flags = ("--config", str(path))
                transcript = subprocess.run([str(classic), *profile_flags], cwd=workspace, env=env, text=True,
                                            input=f"{inspect}\n/quit\n", capture_output=True, timeout=30)
                assert transcript.returncode == 0 and "Lesson 1 · matched · prepared position 1" in transcript.stdout
                local = cli("swarm", "timeline", batch["id"], "--member", "2")
                first_request = next(index for index, event in enumerate(local["worker_events"])
                                     if event["kind"] == "attempt.started")
                index = len(local["captures"]) + len(local["batch_events"]) + len(local.get("tower_events", ())) + first_request
                run_terminal_case(
                    [str(classic.with_name("wairu-next")), *profile_flags], {**env, "COLORTERM": "truecolor"},
                    [("Enter sends", f"{inspect}\r".encode()), ("Swarm timeline", b"\x1b[B" * index + b"\r"),
                     ("Turn opening #1", b"\t\x1b[F"),
                     ("Lesson 1 · matched", b"\x1b"), ("Enter sends", b"/quit\r")],
                    cwd=workspace, dimensions=(24, 80), visible=True, line_input=False, shutdown_timeout=15,
                )
                assert len(script.requests) == 9
        with tty("attached", "swarm", "attach", batch["id"]) as peer:
            peer.terminal(b"Worker preset audit")
