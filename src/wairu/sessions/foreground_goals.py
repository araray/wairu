"""An explicit, process-local goal driver for idle terminal and editor sessions."""

import asyncio
import logging
import sqlite3
from functools import partial

from wairu.sessions.goal_run_requests import block_goal_run
from wairu.sessions.journal import CoordinatorBusy
from wairu.sessions.verified_goals import (
    GoalRevisionChanged,
    _revision,
    goal_view,
    read_verified_goal,
)

logger = logging.getLogger(__name__)
_FLAGS = {"--rounds": "limit", "--route": "route", "--budget": "budget", "--deadline-seconds": "deadline_seconds"}
_SWITCHES = {"--verify-rounds": "verify_rounds", "--fresh-rounds": "fresh_rounds"}
_USAGE = "Use /goal run AT [--rounds N --route INSTANCE:MODEL --budget BUDGET --fresh-rounds --deadline-seconds N]"


def parse_goal_run(arguments):
    positionals = iter(arguments.split())
    if (at := next(positionals, None)) is None:
        raise ValueError(_USAGE)
    values = {}
    for flag in positionals:
        if flag in _SWITCHES:
            name = _SWITCHES[flag]
            if name in values:
                raise ValueError(_USAGE)
            values[name] = True
            continue
        name = _FLAGS.get(flag)
        value = next(positionals, None)
        if name is None or name in values or not value or value.startswith("--"):
            raise ValueError(_USAGE)
        values[name] = _revision(value) if name in {"limit", "deadline_seconds"} else value
    return _revision(at), {**dict.fromkeys(_FLAGS.values()), **values}


def format_goal_driver(view):
    states = {"armed": "armed", "waiting": "waiting for the coordinator",
              "limit_reached": "reached its round limit", "disarmed": "disarmed",
              "failed": "stopped after a failed round", "pending": "needs recovery", "blocked": "blocked",
              "ready_for_review": "ready for review", "deadline_reached": "reached its deadline"}
    state = states.get(view["state"], "idle")
    return f"Goal runner {state}" + (f" · {view['reason']}" if "reason" in view else "")


class ForegroundGoalDriver:
    def __init__(self, journal, workspace, session, config_path, *, local_idle, notify=None, worker_capture=None):
        self.journal = journal
        self.workspace = workspace
        self.session = session
        self.config_path = config_path
        self.local_idle = local_idle
        self.notify = notify
        self.worker_capture = worker_capture
        self.task = None
        self.closed = False
        self.view = {"state": "idle"}

    async def arm(self, arguments):
        at, request = parse_goal_run(arguments)
        return await self._arm(at, request)

    async def arm_queued(self, submission):
        return await self._arm(submission.at, submission.options, submission=submission)

    @property
    def running(self):
        return self.task is not None and not self.task.done()

    async def _arm(self, at, request, *, submission=None):
        from wairu.sessions.goal_rounds import select_goal_run

        if self.running:
            raise ValueError("This foreground goal runner is already armed")
        goal = await asyncio.to_thread(read_verified_goal, self.journal, self.workspace, self.session)
        if self.closed:
            raise ValueError("The foreground session has closed")
        if self.running:
            raise ValueError("This foreground goal runner is already armed")
        _, _, outcome = select_goal_run(goal, at, **request)
        self.view = {"state": outcome or "armed", "goal_id": goal["id"], "requested_at": at}
        if outcome is None:
            self.task = asyncio.create_task(self._run(at, request, submission))
        return goal_view(goal), self.view

    async def _run(self, at, request, submission):
        from llmcore.exceptions import LLMCoreError

        from wairu.cli.main import _load_toml_config
        from wairu.sessions.coding_archive import session_store_client
        from wairu.sessions.goal_runner import goal_model_client, run_verified_goal

        try:
            config = await asyncio.to_thread(_load_toml_config, self.config_path)
            result = await run_verified_goal(
                partial(goal_model_client, self.config_path), self.journal, self.workspace, self.session, at,
                config=config, local_idle=self.local_idle, submission=submission, worker_capture=self.worker_capture,
                open_sessions=partial(session_store_client, self.config_path),
                **request,
            )
            settled = result["goal"]
            self.view = {**self.view, "state": result["outcome"],
                         **({"at": settled["at"]} if settled.get("id") == self.view["goal_id"] else {}),
                         **({"reason": result["reason"]} if result.get("reason") else {})}
        except GoalRevisionChanged:
            self.view = {**self.view, "state": "disarmed"}
        except CoordinatorBusy as exc:
            if submission is not None:
                self.view = {**self.view, "state": "waiting"}
                return
            self.view = {**self.view, "state": "blocked", "reason": str(exc)}
        except LLMCoreError:
            self.view = {**self.view, "state": "blocked", "reason": "The goal worker model client could not be initialized or recovered"}
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.view = {**self.view, "state": "blocked", "reason": str(exc)}
        except Exception:
            logger.exception("Foreground goal execution stopped")
            self.view = {**self.view, "state": "blocked", "reason": "The goal runner stopped. Inspect its durable status."}
        if submission is not None and self.view["state"] == "blocked":
            try:
                await asyncio.to_thread(block_goal_run, self.journal, self.workspace, self.session, submission)
            except (ValueError, OSError, sqlite3.Error):
                logger.debug("Could not retain the blocked goal run receipt", exc_info=True)
        if self.notify is not None:
            try:
                await self.notify(self.view)
            except Exception:
                logger.debug("Could not deliver the foreground goal notice", exc_info=True)

    async def close(self):
        self.closed = True
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
