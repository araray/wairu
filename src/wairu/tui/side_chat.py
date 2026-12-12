"""AVUI pane for an independent, in-memory side conversation."""

import asyncio
import time

from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    AgentTranscript,
    AgentTranscriptModel,
    Label,
    Stack,
    TranscriptRole,
    TranscriptStatus,
)

from wairu.repl.side_chat import side_error, side_usage, validate_question


class SideChatView(Stack):
    def __init__(self, conversation, close, finished):
        self.conversation = conversation
        self.close = close
        self.finished = finished
        self.task = None
        self._stream = None
        self.model = AgentTranscriptModel()
        self.attention = Label("")
        self.status = Label("Enter a side question · Esc hides this pane · /close discards it")
        self.composer = AgentComposer(
            WidgetConfig("side-question", focusable=True, tab_index=1), AgentComposerConfig(persist_history=False),
        )
        self.composer.set_submission_handler(self._submit)
        title = Label(f"Side conversation · {'read-only workspace tools' if conversation.tool_rounds else 'text only'}")
        transcript = AgentTranscript(WidgetConfig("side-transcript", focusable=True, tab_index=2), model=self.model)
        super().__init__(title, transcript, self.attention, self.status, self.composer, id="side-conversation")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1), Length.cells(1), Length.cells(3)])

    def _append(self, role, text, status=TranscriptStatus.COMPLETE):
        return self.model.append_block(role, text, time.time_ns() // 1_000_000, status)

    def _submit(self, text, done):
        command = text.strip()
        if command == "/close":
            asyncio.get_running_loop().call_soon(self.close, self)
        elif command == "/cancel":
            self.cancel()
        elif command.startswith("/"):
            done(False, "Use /cancel or /close in the side conversation.")
            return
        else:
            try:
                self.start(command)
            except ValueError as exc:
                done(False, str(exc))
                return
        done(True, "")

    def start(self, question):
        if self.task is not None and not self.task.done():
            raise ValueError("A side question is running. Use /cancel to interrupt it.")
        question = validate_question(question)
        self._append(TranscriptRole.USER, question)
        self.status.set_text("Answering side question… · /cancel interrupts it")
        self.task = asyncio.create_task(self._answer(question))
        self.task.add_done_callback(self._finished)

    def _finished(self, task):
        if not task.cancelled():
            self.finished(self)

    def cancel(self):
        if self.task is not None and not self.task.done() and not self.task.cancelling():
            self.task.cancel()
            self._finish_stream(TranscriptStatus.CANCELLED)
            self.status.set_text("Side question cancelled · Esc returns to the main chat")

    def _token(self, text):
        if self._stream is None:
            self._stream = self._append(TranscriptRole.ASSISTANT, "", TranscriptStatus.STREAMING)
        self.model.append_chunk(self._stream, text)

    def _tool_activity(self, name, _arguments, status):
        self.status.set_text(f"Side question · {name} · {status}")

    def _finish_stream(self, status):
        if self._stream is None:
            return None
        block = self.model.block(self._stream)
        self.model.set_status(self._stream, status)
        self._stream = None
        return block

    async def _answer(self, question):
        try:
            text, usage = await self.conversation.ask(
                question, on_token=self._token, on_tool_activity=self._tool_activity,
            )
        except Exception as exc:
            self._finish_stream(TranscriptStatus.FAILED)
            self._append(TranscriptRole.SYSTEM, side_error(exc), TranscriptStatus.FAILED)
            self.status.set_text("Enter another question · Esc returns to the main chat")
        else:
            streamed = self._finish_stream(TranscriptStatus.COMPLETE)
            if streamed is None or streamed.content.strip() != text.strip():
                self._append(TranscriptRole.ASSISTANT, text)
            self._append(TranscriptRole.SYSTEM, side_usage(usage))
            self.status.set_text("Enter a follow-up · Esc returns to the main chat")

    async def shutdown(self):
        if self.task:
            self.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
