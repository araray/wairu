"""Opt-in private trace production for leased native execution."""

from __future__ import annotations

import asyncio
import logging
import shlex
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.coding_receipts import UnsettledTurn

logger = logging.getLogger(__name__)


def prepare_capture_directory(directory: Path) -> Path:
    """Create an explicitly selected trace directory under its existing parent."""
    directory = directory.absolute()
    directory.mkdir(mode=0o700, exist_ok=True)
    return directory


def local_capture_directory(journal) -> Path:
    """Create the private trace directory beside the already-open journal."""
    from wairu.sessions.tool_artifacts import _private_directory

    directory = journal.path.parent / "traces"
    _private_directory(directory, create=True)
    return directory


def interactive_trace_capture(session, args: str) -> str | None:
    """Shared terminal command for host capture at the next turn boundary."""
    words = args.casefold().split()
    if words[:1] != ["capture"]:
        return None
    modes = {"on": "metadata", "http": "http", "context": "context", "off": "off", "default": "default"}
    if len(words) > 2 or (len(words) == 2 and words[1] not in modes):
        raise ValueError("Use /trace capture [on|http|context|off|default].")
    if len(words) == 2:
        session.set_trace_capture(modes[words[1]])
    return f"Trace capture for the next turn · {session.trace_capture_status()}"


@asynccontextmanager
async def capture_recorded_turn(
    receipts, directory: Path, *, worker=None, context=False, http=False, http_bodies=None, notice=None,
    opened: Callable[[Path | None], None] | None = None,
    draft_context=None, worker_opening=False,
):
    from wairu.sessions.trace import TraceRecorder

    stem = (f"swarm-{worker['batch']}-{worker['member']}-g{worker['generation']}-i{worker['iteration']}"
            if worker else receipts.id)
    private_worker = worker is not None and receipts.worker.owner_memory is not None
    try:
        if private_worker and (not context or directory.resolve().is_relative_to(Path(receipts.workspace).resolve())):
            raise ValueError("Private worker capture requires a context trace directory outside the workspace")
        directory = await asyncio.to_thread(prepare_capture_directory, directory)
        path = directory / f"{stem}-{uuid.uuid4().hex}.jsonl"
        recorder = TraceRecorder(
            path, turn_id=receipts.id, provider_attempts=True, trace_context=context,
            trace_http=http and not private_worker, trace_http_bodies=None if private_worker else http_bodies,
            body_workspace=receipts.workspace, draft_context=draft_context, private_worker=private_worker,
            **({"worker": worker} if worker else {}),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        if notice is None:
            logger.warning("Could not open private worker trace (%s)", type(exc).__name__)
        else:
            notice(f"Could not open the private trace in {directory} ({type(exc).__name__}).")
        if opened is not None:
            opened(None)
        yield None
        return

    exit_code = 1
    try:
        if worker is not None and not worker_opening:
            from wairu.sessions.trace_catalog import index_worker_capture

            await index_worker_capture(receipts, path, recorder, worker)
        elif worker is None and receipts.interactive:
            from wairu.sessions.trace_catalog import index_capture

            await asyncio.to_thread(index_capture, receipts, path, recorder)
        if notice is not None and not worker_opening:
            notice(f"Private trace {shlex.quote(str(path))}")
        if opened is not None:
            opened(path)
        yield recorder
    except UnsettledTurn:
        if receipts.blocked:
            recorder.receipt("turn.suspended", receipts.tail)
        raise
    except (asyncio.CancelledError, KeyboardInterrupt):
        exit_code = 130
        raise
    else:
        exit_code = 130 if getattr(receipts, "cancelled", None) else 0
    finally:
        await recorder.aclose(exit_code)


@dataclass(frozen=True)
class WorkerCapture:
    directory: Path
    context: bool = False
    http: bool = False
    notice: Callable[[str], None] | None = None
    http_bodies: int | None = None

    def __call__(self, receipts):
        return capture_recorded_turn(
            receipts, self.directory, worker=receipts.trace_scope(),
            context=self.context, http=self.http, http_bodies=self.http_bodies, notice=self.notice,
        )

    def announce(self, recorder):
        if recorder is not None and self.notice is not None:
            self.notice(f"Private trace {shlex.quote(str(recorder.path))}")

    @asynccontextmanager
    async def opening(self, receipts):
        from wairu.sessions.trace_catalog import register_capture_at_worker_open

        worker = {**receipts.trace_scope(), "after": 1}
        async with capture_recorded_turn(
            receipts, self.directory, worker=worker, context=self.context, http=self.http,
            http_bodies=self.http_bodies, notice=self.notice, worker_opening=True,
        ) as recorder:
            register = register_capture_at_worker_open(receipts, recorder, worker) if recorder else None
            yield recorder, register


def operator_worker_capture(directory, http_bodies=None):
    """Open the private directory selected for a headless worker capture."""
    if directory is None:
        if http_bodies is not None:
            raise ValueError("Use --trace-http-bodies with --trace-dir.")
        return None
    from wairu.sessions.tool_artifacts import _private_directory

    directory = directory.absolute()
    try:
        _private_directory(directory, create=True)
    except OSError as exc:
        raise ValueError(
            f"Cannot use {str(directory)!r} for --trace-dir. Specify a new directory under an existing "
            f"parent or an existing directory you own with mode 0700. {exc}"
        ) from exc
    return WorkerCapture(directory, context=True, http=True, http_bodies=http_bodies)


@dataclass(frozen=True)
class CouncilCapture:
    directory: Path
    context: bool = False
    http: bool = False
    http_bodies: int | None = None

    @asynccontextmanager
    async def __call__(self, council_id, *, workspace=None):
        from wairu.sessions.trace import TraceRecorder

        path = self.directory / f"council-{council_id}-{uuid.uuid4().hex}.jsonl"
        try:
            recorder = TraceRecorder(
                path, council_id=council_id, provider_attempts=True,
                trace_context=self.context, trace_http=self.http,
                trace_http_bodies=self.http_bodies, body_workspace=workspace,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Could not open private council trace (%s)", type(exc).__name__)
            yield None
            return
        exit_code = 1
        try:
            yield recorder
        except (asyncio.CancelledError, KeyboardInterrupt):
            exit_code = 130
            raise
        else:
            exit_code = 0
        finally:
            await recorder.aclose(exit_code)


@dataclass(frozen=True)
class WorkflowModelCapture:
    directory: Path
    context: bool = False
    http: bool = False
    http_bodies: int | None = None

    @asynccontextmanager
    async def __call__(self, writer, scope, effect):
        from wairu.sessions.trace import TraceRecorder
        from wairu.sessions.trace_catalog import index_workflow_model_capture

        path = self.directory / f"model-{scope['call_id']}-{uuid.uuid4().hex}.jsonl"
        try:
            recorder = TraceRecorder(
                path, workflow_model=scope, provider_attempts=True, trace_context=self.context,
                trace_http=self.http, trace_http_bodies=self.http_bodies, body_workspace=writer.workspace,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Could not open private workflow model trace (%s)", type(exc).__name__)
            yield None
            return
        exit_code = 1
        try:
            indexed = await asyncio.to_thread(index_workflow_model_capture, writer, effect, recorder)
            if indexed:
                with recorder.attempt(schemas=0, feedback=0, staged=0):
                    yield recorder
            else:
                yield None
        except (asyncio.CancelledError, KeyboardInterrupt):
            exit_code = 130
            raise
        else:
            exit_code = 0 if indexed else 1
        finally:
            await recorder.aclose(exit_code)
