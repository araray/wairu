"""Rehearse the NEXT terminal in a disposable workspace with scripted worker receipts."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import replacement

ITEMS = [
    "Check the midnight crossing",
    "Read the published timetable",
    "Trace the clock comparison",
    "Test a zero-minute journey",
    "Verify the return journey",
    "Compare holiday schedules",
    "Review the trip summary",
    "Check daylight changes",
    "Locate older fixtures",
    "Test a delayed departure",
    "Inspect the arrival display",
    "Collect the review notes",
]


def vote(request):
    message = next(m for m in request["messages"] if m["role"] == "user")
    brief = json.loads(message["content"])
    return json.dumps(
        {
            "choice": brief["options"][0],
            "rationale": "The 23:55 ferry reaches the other bank at 00:20 the next day.",
            "strongest_objection": "Equal clock times could mean a zero-minute trip.",
            "verification": "Check that the crossing takes 25 minutes and equal times take zero.",
        }
    )


def prepare(root, workspace, council):
    """Only the Council fixture uses HTTP. Shut its loopback server before opening AVUI."""
    paths = [str(Path(__file__).resolve().parents[1] / "src")]
    if os.environ.get("PYTHONPATH"):
        paths.extend(
            str(Path(p).resolve()) for p in os.environ["PYTHONPATH"].split(os.pathsep) if p
        )
    if not council:
        env = replacement.isolated_environment(root)
        (root / "wairu.toml").touch()
        return env, None
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        raise SystemExit("Run with the Python interpreter from the Wairu NEXT environment.")
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=vote)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", root, endpoint)
        env["PYTHONPATH"] = os.pathsep.join(paths)

        def cli(action, *args):
            print(f"Preparing local Council · {action}", flush=True)
            code, timeout, output, failure = replacement.invoke(
                entry,
                ["--config", str(root / "wairu.toml"), "council", action, *args],
                env,
                workspace,
                60,
            )
            if code or timeout:
                raise RuntimeError(
                    f"Local Council {action} failed. Check the Wairu NEXT installation. "
                    + (failure or output).decode(errors="replace")[-300:]
                )
            return json.loads(output)

        parent = cli(
            "run",
            "--record",
            "--question",
            "How should we count an overnight crossing?",
            "--option",
            "Use the next calendar day",
            "--option",
            "Report an invalid trip",
            "--seat",
            f"pilot=deepseek:{replacement.MODEL}",
            "--seat",
            "reader=deepseek:deepseek-reasoner",
        )["council_id"]
        cli("workgroup", parent, "guaiba", "--member", "pilot", "--member", "reader")
        cli(
            "poll",
            parent,
            "overnight",
            "--question",
            "Which regression belongs in the timetable suite?",
            "--option",
            "Test both boundaries",
            "--option",
            "Test only the last departure",
            "--workgroup",
            "guaiba",
        )
        polls = cli("polls", parent)
        if len(polls) != 1 or polls[0]["state"] != "closed" or len(script.requests) != 4:
            raise RuntimeError("The local fixture did not record two complete votes.")
    return env, parent


class TourSession:
    next_profile = True
    provider = "demo"
    model = "local"

    active_engine = "lite"

    def __init__(self, profile, parent, usage=False):
        from wairu.repl.commands import CommandRegistry, CommandSpec

        registry = CommandRegistry()
        for name, help_text in [
            ("theme", "Choose a view for this tour"),
            ("usage", "Open local activity with /usage view"),
            ("status", "Open local runtime details with /status view"),
            ("quit", "End the local tour"),
            ("swarm", "Inspect the scripted ferry crew"),
            ("polls", "Browse follow-up votes"),
        ]:
            if (name == "polls" and not parent) or (name == "swarm" and usage):
                continue
            registry.register(CommandSpec(name, lambda _: None, source="tour", help=help_text))
        self._command_handler = SimpleNamespace(registry=registry)
        self.turns = 0
        self.config_path = profile
        self.commands = "/swarm, /polls" if parent else "/swarm"
        self.opening = "/polls" if parent else "/swarm"
        if usage:
            self.commands = self.opening = "/usage view"

    def get_session_info(self):
        return {
            "session_id": "ferry-review",
            "provider": self.provider,
            "model": self.model,
            "engine": self.active_engine,
            "turn_count": self.turns,
        }

    def get_transcript(self):
        return [
            {
                "role": "assistant",
                "content": f"Press Enter to open {self.opening}.\nFerry review · {self.commands}, /theme or /quit. Alt+V cycles views.\n"
                "Scripted receipts. Alt+K browses commands. No model is connected.",
            }
        ]

    def _wairu_config_section(self, name):
        return {}

    def attach_ui(self, ui):
        self.ui = ui


async def record_usage(session):
    """Two verifiable closed turns. The session never dispatches a model request."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import default_journal
    from wairu.sessions.usage import UsageRoute, UsageTally

    tally = UsageTally()
    session._tool_dispatcher = SimpleNamespace(usage_tally=tally)
    session._record_coding_turns = True
    async with default_journal().retain_wal():
        for model, question, answer, inputs, outputs in [
            (
                "planner",
                "Does the crossing span midnight?",
                "Yes, the ferry departs at 23:55.",
                2080,
                520,
            ),
            ("coder", "How long is the crossing?", "It takes 25 minutes.", 5780, 1445),
        ]:
            print(f"Preparing local turn · {model}", flush=True)
            turn = CodingReceipts(default_journal(), str(Path.cwd()), parent="ferry-review")
            await turn.open_interactive(
                llmcore_session_id="ferry-review",
                display_prompt=question,
                provider="demo",
                model=model,
            )
            await turn.add("attempt.started", "0", step=0)
            await turn.add(
                "attempt.settled",
                "0",
                step=0,
                text=answer,
                calls=[],
                model_usage={
                    "version": 1,
                    "source": "provider-reported",
                    "fields": {
                        "provider": "demo",
                        "configured_instance": "review",
                        "model": model,
                        "prompt_tokens": inputs,
                        "completion_tokens": outputs,
                        "reported_cost_usd": inputs * 0.000001,
                    },
                },
            )
            await turn.add("turn.closed", "", response=answer)
            tally.begin_turn()
            tally.record_call(
                inputs,
                outputs,
                cost_usd=inputs * 0.000001,
                route=UsageRoute("demo", model, "review"),
                source="provider-reported",
            )
            session.turns += 1


async def present(root, parent, usage=False):
    # Import the client only after switching to the disposable home and project.
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult
    from wairu.tui.avui_app import WairuAvui

    session = TourSession(root / "wairu.toml", parent, usage)
    batch = SwarmReceipts(default_journal(), str(Path.cwd()), "ferry-review")
    shortcuts = {"/swarm": f"/swarm watch {batch.id}"}
    if usage:
        shortcuts.clear()
    if parent:
        shortcuts["/polls"] = f"/council polls {parent}"

    started = asyncio.Event()

    class Tour(WairuAvui):
        def submit(self, draft, done):
            command = draft.strip()
            if command == "/quit":
                done(True, "")
                self.app.stop(reason="tour complete")
            elif command in ("/usage view", "/status view", "/help --browse"):
                super().submit(command, done)
            elif command in shortcuts:
                super().submit(shortcuts[command], done)
                if command == "/swarm":
                    started.set()
            elif command.split()[:1] == ["/theme"] and "--save" not in command:
                super().submit(command, done)
            else:
                done(False, f"Local review only. Try {session.commands}, /theme or /quit.")

    if usage:
        await record_usage(session)
    host = Tour(session)
    if usage:
        await host.theme.select("cais")
        await host.run(draft=session.opening)
        return

    async def advance():
        await started.wait()
        for member in range(2, len(ITEMS) + 1):
            await asyncio.sleep(3)
            if member + 2 <= len(ITEMS):
                await batch.member_event(member + 2, None)
            report = SubagentResult(ok=True, summary=ITEMS[member - 1] + " · sample report")
            await batch.member_event(member, report)
        await batch.record("close", "batch.closed", {"state": "completed"})

    with batch.claim():
        await batch.record(
            "open",
            "batch.opened",
            {
                "version": 1,
                "session_id": batch.parent,
                "description": "Overnight ferry review · local simulation",
                "items": ITEMS,
                "member_control": 1,
            },
        )
        for member in (1, 2, 3):
            await batch.member_event(member, None)
        await batch.member_event(
            1, SubagentResult(ok=True, summary="The crossing takes 25 minutes.")
        )
        await host.theme.select("farol" if parent else "revoada")
        workers = asyncio.create_task(advance())
        try:
            await host.run(draft=session.opening)
        finally:
            workers.cancel()
            try:
                await workers
            except asyncio.CancelledError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", choices=("swarm", "council", "usage"), nargs="?", default="swarm")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Open the tour in an interactive terminal.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    with TemporaryDirectory(prefix="next-ferry-") as directory:
        root = Path(directory).resolve()
        workspace = root / "workspace"
        workspace.mkdir()
        env, parent = prepare(root, workspace, args.start == "council")
        env.pop("NO_COLOR", None)
        env.update(
            {
                k: os.environ[k]
                for k in ("TERM", "COLORTERM", "LANG", "LC_ALL", "NO_COLOR")
                if k in os.environ
            }
        )
        with chdir(workspace), patch.dict(os.environ, env, clear=True):
            asyncio.run(present(root, parent, args.start == "usage"))


if __name__ == "__main__":
    main()
