"""Find and reopen recorded conversations with AVUI's native widgets."""

from __future__ import annotations

import asyncio
import sqlite3
from uuid import uuid4

from avui import Application
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    Label,
    ListSelectionMode,
    ListView,
    Stack,
    TextView,
    TextWrap,
)

from wairu.repl.rewind import REWIND_EFFECTS, turn_label, turn_preview
from wairu.sessions.response_schema import response_failure_text
from wairu.sessions.session_history import SessionSelection
from wairu.sessions.tool_outcomes import recorded_reply_notices

_PAGE_SIZE = 12
_TRANSCRIPT_SIZE = 4
_BROWSER_HINT = "Enter opens · Right reads transcript · Tab to search · Esc back"
_BROWSER_TRACKS = [Length.cells(1), Length.fill(), Length.cells(5), Length.cells(1), Length.cells(3)]


class _SessionList(ListView):
    def __init__(self, activate, preview, identifier="session-history-list"):
        super().__init__(WidgetConfig(identifier, tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.activate = activate
        self.preview = preview

    def activate_cursor(self):
        return self.cursor_key is not None and self.activate(self.cursor_key)

    def move_cursor(self, delta):
        moved = super().move_cursor(delta)
        if moved:
            self.preview(self.cursor_key)
        return moved

    def move_cursor_edge(self, end):
        moved = super().move_cursor_edge(end)
        self.preview(self.cursor_key)
        return moved

    def type_ahead(self, text):
        moved = super().type_ahead(text)
        if moved:
            self.preview(self.cursor_key)
        return moved


class RewindBrowser(Stack):
    def __init__(self, rewind, page, close, reopen):
        self.rewind, self.close, self.reopen = rewind, close, reopen
        self.pages, self.index = [page], 0
        self.rows = {}
        self.task = None
        self.requests = {}
        self.heading = Label("")
        self.list = _SessionList(self._activate, self._preview, "rewind-turns")
        self.detail = TextView(WidgetConfig("rewind-preview", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.hint = Label("Enter branches after the selected reply · Esc returns to chat")
        super().__init__(self.heading, Label(REWIND_EFFECTS), self.list, self.detail, self.hint, id="rewind-history")
        self.set_tracks([Length.cells(1), Length.cells(2), Length.fill(), Length.fill(), Length.cells(1)])
        self._display()

    def _display(self):
        page = self.pages[self.index]
        self.heading.set_text(f"Rewind conversation · page {self.index + 1}")
        self.rows = {row["turn_id"]: row for row in reversed(page["turns"])}
        rows = [{"id": key, "label": turn_label(row)} for key, row in self.rows.items()]
        if page["next_cursor"]:
            rows.append({"id": "older", "label": "Older turns"})
        if self.index:
            rows.append({"id": "newer", "label": "Newer turns"})
        self.list.model.replace_all(rows)
        self.list.move_cursor_edge(False)
        self._preview(self.list.cursor_key)

    def _preview(self, key):
        row = self.rows.get(key)
        self.detail.set_text(turn_preview(row) if row else "Enter loads this page.")
        self.detail.scroll_to_line(0)

    def _activate(self, key):
        if self.task is not None and not self.task.done():
            return False
        self.task = asyncio.create_task(self._choose(key))
        return True

    async def _choose(self, key):
        try:
            if key in ("older", "newer"):
                if key == "older" and self.index + 1 == len(self.pages):
                    self.pages.append(await self.rewind.page(self.pages[self.index]["next_cursor"]))
                self.index += 1 if key == "older" else -1
                self._display()
                return
            self.hint.set_text("Opening the verified history…")
            await self.rewind.open(key, self.requests.setdefault(key, uuid4()))
            self.reopen()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))

    def back(self):
        if self.task is None or self.task.done():
            self.close(self)

    async def shutdown(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


class SessionBrowser(Stack):
    def __init__(self, history, first, query, close, reopen, *, by_turn=False, pending_only=False, attach=False):
        self.history = history
        self.attach = attach
        self.query = query
        self.by_turn = by_turn
        self.pending_only = pending_only
        self.close = close
        self.reopen = reopen
        self.pages = [first]
        self.index = 0
        self.rows = {}
        self.task = None
        self.router = None
        self.key_handler = None
        self.transcript = None
        self.transcript_first = None
        self.transcript_match = None
        self.transcript_index = 0
        self.transcript_cursors = []
        self.heading = Label("")
        self.detail = TextView(WidgetConfig("session-history-detail", focusable=True, tab_index=2))
        self.detail.set_wrap(TextWrap.WORD)
        self.search = AgentComposer(WidgetConfig("session-history-search", focusable=True, tab_index=3),
                                    AgentComposerConfig(persist_history=False))
        self.search.set_submission_handler(self._search)
        self.list = _SessionList(self._activate, self._preview)
        self.hint = Label(_BROWSER_HINT)
        super().__init__(self.heading, self.list, self.detail, self.hint, self.search, id="session-history")
        self.set_tracks(_BROWSER_TRACKS)
        self._display()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = None
            self.router = None
        if self.task is not None and not self.task.done():
            self.task.cancel()
        super().on_unmount()

    def _key(self, context):
        key = context.event.payload.get("key")
        if key == "Esc":
            self._exit_transcript() if self.transcript is not None else self.close()
        elif self.transcript is not None and key in {"Left", "Right", "Enter"}:
            if key == "Enter":
                self._start(self._select, self.transcript["session_id"])
            else:
                index = self.transcript_index + (1 if key == "Left" else -1)
                if 0 <= index < len(self.transcript_cursors):
                    self._start(self._read_transcript, self.transcript["session_id"], index)
        elif key == "Right" and self.tree.focused_widget is self.list and (row := self.rows.get(self.list.cursor_key)):
            match = row.get("match_turn_id") or ((row.get("migrated") or row.get("imported")) and row.get("excerpt"))
            self._start(self._read_transcript, row["session_id"], 0, row if match else None)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _display(self):
        page = self.pages[self.index]
        self.heading.set_text(self._result_heading())
        if self.by_turn:
            self.rows = {f"turn:{row['match_turn_id']}": row for row in page["sessions"]}
            rows = [{"id": key, "label": f"{row['excerpt']} · {row['title']}"}
                    for key, row in self.rows.items()]
        else:
            self.rows = {f"session:{row['session_id']}": row for row in page["sessions"]}
            rows = [{"id": key, "label": f"{row['state']} · {row['title']}"} for key, row in self.rows.items()]
        if self.query or self.pending_only:
            rows.append({"id": "all", "label": "All workspace sessions"})
        if page["next_cursor"] is not None:
            rows.append({"id": "older", "label": "Older results"})
        if self.index:
            rows.append({"id": "newer", "label": "Newer results"})
        self.list.model.replace_all(rows)
        self.list.move_cursor_edge(False)
        self._preview(self.list.cursor_key)
        self.hint.set_text(self._result_hint())

    def _result_heading(self):
        heading = "Pending conversations" if self.pending_only else "Matching turns" if self.by_turn else "Workspace sessions"
        if self.attach:
            heading = f"Shared host · {heading}"
        if self.query:
            heading += f" · {self.query}"
        return f"{heading} · page {self.index + 1}"

    def _result_hint(self):
        if self.by_turn and self.query is None:
            return "Type words to find a saved turn · Esc back"
        if self.pending_only:
            return f"Enter {'attaches' if self.attach else 'reopens'} · Tab searches all sessions · Esc back"
        if self.by_turn:
            return "Enter reads the matched turn · Tab to search · Esc back"
        return _BROWSER_HINT.replace("opens", "attaches") if self.attach else _BROWSER_HINT

    def _preview(self, key):
        if row := self.rows.get(key):
            excerpt = row.get("excerpt") or row["preview"]
            meta = f"{row['session_id']} · {row['updated_at'][:10]} · {row['settled_turns']} settled turns"
            if self.by_turn:
                meta = f"{row['session_id']} · turn {row['match_turn_id']} · {row['role']} · {row['matched_at'][:10]}"
            if engine := row.get("resume_engine"):
                meta += f" · {engine.title()}"
            if row.get("source_parent"):
                meta += f"\nForked from {row['source_parent']} · {row['source_turn_id'][:8]}"
            if row.get("title_source") == "generated":
                meta += "\nModel-generated title"
            self.detail.set_text(f"{meta}\n{excerpt}" if excerpt else meta)
        elif key in {"older", "newer"}:
            self.detail.set_text("Press Enter to load this page.")
        elif key == "all":
            self.detail.set_text("Press Enter to show all workspace sessions.")
        elif self.by_turn:
            self.detail.set_text("Enter search text." if self.query is None else "No saved turns match.")
        else:
            self.detail.set_text("No recorded sessions match.")
        self.detail.scroll_to_line(0)

    def _start(self, action, *args):
        if self.task is not None and not self.task.done():
            return False
        self.task = asyncio.create_task(self._run(action, *args))
        return True

    async def _run(self, action, *args):
        try:
            await action(*args)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))

    def _search(self, draft, done):
        accepted = self._start(self._load, draft.strip() or None, None)
        done(accepted, "History is loading" if not accepted else "")

    def _activate(self, key):
        if self.task is not None and not self.task.done():
            return False
        if key == "all":
            return self._start(self._load, None, None, False)
        if key == "older" and self.index + 1 == len(self.pages):
            return self._start(self._load, self.query, self.pages[self.index]["next_cursor"])
        if key in {"older", "newer"}:
            self.index += 1 if key == "older" else -1
            self._display()
            return True
        row = self.rows[key]
        if self.by_turn:
            return self._start(self._read_transcript, row["session_id"], 0, row)
        return self._start(self._select, row["session_id"])

    async def _load(self, query, cursor, by_turn=None):
        by_turn = self.by_turn if by_turn is None else by_turn
        pending_only = self.pending_only and cursor is not None
        page = await self.history.browse(
            query=query, cursor=cursor, limit=_PAGE_SIZE,
            by_turn=by_turn, pending_only=pending_only,
        )
        if cursor is None:
            self.query, self.pages, self.index = query, [page], 0
            self.by_turn, self.pending_only = by_turn, pending_only
        else:
            self.pages.append(page)
            self.index += 1
        self._display()
        if self.tree is not None:
            self.tree.focus_manager.request_focus(self.list if self.rows or self.query else self.search, "history-results")

    async def _select(self, session_id):
        row = await self.history.show(session_id, limit=0)
        self.reopen(SessionSelection(row["session_id"], row["resume_turn_id"], engine=row.get("resume_engine")))

    async def _read_transcript(self, session_id, index, match=None):
        if self.transcript is not None and index == 0:
            page = self.transcript_first
        else:
            cursor = self.transcript_cursors[index] if index else None
            anchor = match.get("match_turn_id") if match else None
            page = await self.history.show(
                session_id, limit=1 if anchor else _TRANSCRIPT_SIZE, cursor=cursor, at_turn=anchor,
            )
        if self.transcript is None:
            self.transcript_first, self.transcript_cursors = page, [None]
            self.transcript_match = match
            self.list.set_visibility(Visibility.HIDDEN)
            self.search.set_visibility(Visibility.HIDDEN)
            self.set_tracks([Length.cells(1), Length.cells(0), Length.fill(), Length.cells(1), Length.cells(0)])
            self.tree.focus_manager.request_focus(self.detail, "session-transcript")
        self.transcript, self.transcript_index = page, index
        if (cursor := page["next_cursor"]) and index + 1 == len(self.transcript_cursors):
            self.transcript_cursors.append(cursor)
        self.heading.set_text(f"Transcript · {page['title']} · page {index + 1}")
        blocks = [self._turn_text(turn) for turn in page["turns"]]
        if history := page.get("archive_history") or page.get("legacy_history"):
            heading = "Imported archive"
            if "legacy_history" in page:
                source = page.get("legacy", {}).get("source_harness")
                heading = f"Imported from {source}" if source else "Migrated history"
            blocks.insert(0, heading + "\n" + "\n\n".join(
                f"{row['role'].capitalize()}\n{row['content']}" for row in history
            ))
        if index == 0 and (match := self.transcript_match):
            if "match_steering_position" in match:
                source = "Your steering"
            elif "match_tool_seq" in match:
                source = "Wairu during tools"
            else:
                source = "You" if match["role"] == "user" else "Wairu"
            blocks.insert(0, f"Match · {source}\n{match['excerpt']}")
        self.detail.set_text("\n\n".join(blocks) or "No settled turns.")
        self.detail.scroll_to_line(0)
        keys = []
        if cursor:
            keys.append("Left older")
        if index:
            keys.append("Right newer")
        self.hint.set_text(" · ".join([*keys, "Enter attaches" if self.attach else "Enter reopens", "Esc sessions"]))

    @staticmethod
    def _turn_text(turn):
        prompt, response = turn["prompt"] or "", turn["response"] or ""
        if (turn["prompt_chars"] or 0) > len(prompt):
            prompt += "… [excerpt]"
        if (turn["response_chars"] or 0) > len(response):
            response += "… [excerpt]"
        if reason := turn.get("response_validation_reason"):
            response = response_failure_text(reason)
        shown = [f"{turn['settled_at'][:10]} · You", prompt]
        for row in turn.get("tool_texts", ()):
            text = row["text"]
            if row["text_chars"] > len(text):
                text += "… [excerpt]"
            shown.extend(["Wairu · tool round", text])
        if omitted := turn.get("tool_texts_omitted"):
            shown.append(f"More tool-round messages on reopen ({omitted})")
        shown.extend(f"Steer · {row['text']}" for row in turn.get("steering", ()))
        shown.extend(recorded_reply_notices(turn))
        if response:
            shown.extend(["Wairu", response])
        return "\n".join(shown)

    def _exit_transcript(self):
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.transcript = self.transcript_first = self.transcript_match = None
        self.transcript_cursors = []
        self.list.set_visibility(Visibility.VISIBLE)
        self.search.set_visibility(Visibility.VISIBLE)
        self.set_tracks(_BROWSER_TRACKS)
        self.heading.set_text(self._result_heading())
        self._preview(self.list.cursor_key)
        self.hint.set_text(self._result_hint())
        self.tree.focus_manager.request_focus(self.list, "history-results")


async def browse_companion_sessions(history, *, query=None, by_turn=False, pending_only=False):
    from wairu.tui.turn_observer import TurnObserver

    first = await history.browse(query=query, limit=_PAGE_SIZE, by_turn=by_turn, pending_only=pending_only)
    app = Application(id="wairu-shared-sessions", title="Wairu shared sessions")
    selected = None

    def attach(selection):
        nonlocal selected
        if selection.turn_id is None:
            raise ValueError("This conversation has no recorded turn to attach. Its settled history is available here.")
        selected = selection
        app.stop(reason="attach to recorded conversation")

    app.set_root(SessionBrowser(
        history, first, query, lambda: app.stop(reason="session browser closed"), attach,
        by_turn=by_turn, pending_only=pending_only, attach=True,
    ))
    await app.run_until_stopped()
    if selected is not None:
        await TurnObserver(
            history.socket_path, history.workspace, selected.turn_id, conversation=True,
            include_darwin=selected.engine == "darwin",
        ).run()
