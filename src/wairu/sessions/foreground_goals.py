"""An explicit, process-local goal driver for idle terminal and editor sessions."""

import asyncio
import logging
import sqlite3
from functools import partial

from wairu.sessions.verified_goals import (
    GoalRevisionChanged,
    _revision,
    goal_view,
    read_verified_goal,
)

logger = logging.getLogger(__name__)
_FLAGS = {"--rounds": "limit", "--route": "route", "--budget": "budget", "--deadline-seconds": "deadline_seconds"}
_SWITCHES = {"--verify-rounds": "verify_rounds", "--fresh-rounds": "fresh_rounds"}
_USAGE = "Use /goal run AT [--rounds N --route INSTANCE/MODEL --budget BUDGET --fresh-rounds --deadline-seconds N]"


def _request(arguments):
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
    states = {"armed": "armed", "limit_reached": "reached its round limit", "disarmed": "disarmed",
              "failed": "stopped after a failed round", "pending": "needs recovery", "blocked": "blocked",
              "ready_for_review": "ready for review", "deadline_reached": "reached its deadline"}
    state = states.get(view["state"], "idle")
    return f"Goal runner {state}" + (f" · {view['reason']}" if "reason" in view else "")


class ForegroundGoalDriver:
    def __init__(self, journal, workspace, session, config_path, *, local_idle, notify=None):
        self.journal = journal
        self.workspace = workspace
        self.session = session
        self.config_path = config_path
        self.local_idle = local_idle
        self.notify = notify
        self.task = None
        self.closed = False
        self.view = {"state": "idle"}

    async def arm(self, arguments):
        from wairu.sessions.goal_runner import select_goal_run

        if self.task is not None and not self.task.done():
            raise ValueError("This foreground goal runner is already armed")
        at, request = _request(arguments)
        goal = await asyncio.to_thread(read_verified_goal, self.journal, self.workspace, self.session)
        if self.closed:
            raise ValueError("The foreground session has closed")
        if self.task is not None and not self.task.done():
            raise ValueError("This foreground goal runner is already armed")
        _, _, outcome = select_goal_run(goal, at, **request)
        self.view = {"state": outcome or "armed", "goal_id": goal["id"], "requested_at": at}
        if outcome is None:
            self.task = asyncio.create_task(self._run(at, request))
        return goal_view(goal), self.view

    async def _run(self, at, request):
        from llmcore.exceptions import LLMCoreError

        from wairu.cli.main import _load_toml_config
        from wairu.sessions.goal_runner import goal_model_client, run_verified_goal

        try:
            config = await asyncio.to_thread(_load_toml_config, self.config_path)
            result = await run_verified_goal(
                partial(goal_model_client, self.config_path), self.journal, self.workspace, self.session, at,
                config=config, local_idle=self.local_idle, **request,
            )
            settled = result["goal"]
            self.view = {**self.view, "state": result["outcome"],
                         **({"at": settled["at"]} if settled.get("id") == self.view["goal_id"] else {}),
                         **({"reason": result["reason"]} if result.get("reason") else {})}
        except GoalRevisionChanged:
            self.view = {**self.view, "state": "disarmed"}
        except LLMCoreError:
            self.view = {**self.view, "state": "blocked", "reason": "The goal worker model client could not be initialized or recovered"}
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.view = {**self.view, "state": "blocked", "reason": str(exc)}
        except Exception:
            logger.exception("Foreground goal execution stopped")
            self.view = {**self.view, "state": "blocked", "reason": "The goal runner stopped. Inspect its durable status."}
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
