"""Browse sealed council decisions and bring them into chat or plan review."""

import asyncio
import sqlite3

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextBuffer, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.council_comparison import MAX_COMPARED_COUNCILS, format_council_comparison
from wairu.sessions.council_memo import (
    format_council_ballots,
    format_council_memo,
    select_council_ballots,
)
from wairu.sessions.session_plans import format_plan
from wairu.tui.trace_browser import TraceEntryList


class CouncilHistory(Stack):
    def __init__(self, page, *, scope, read_page, read_memo, compare, add_to_draft, close,
                 preview_plan=None, stage_plan=None, accept_plan=None, reuse_roster=None,
                 open_evidence=None, read_audits=None, open_followups=None):
        self.read_page, self.read_memo = read_page, read_memo
        self.add_to_draft, self.close = add_to_draft, close
        self.scope = scope
        self.compare = compare
        self.preview_plan, self.stage_plan, self.accept_plan = preview_plan, stage_plan, accept_plan
        self.reuse_roster = reuse_roster
        self.open_evidence = open_evidence
        self.open_followups = open_followups
        self.read_audits = read_audits
        self.audits = []
        self.audit_source = None
        self.linked_from = []
        self.marked = {}
        self.comparing = False
        self.cursors = [None]
        self.load_task = self.memo = self.selected = None
        self.memo_text = ""
        self.plan = None
        self.ballot_round = self.ballot_seat = None
        self.choosing_option = False
        self.title = Label("")
        self.selection = TraceEntryList(self.activate, self._toggle_comparison_mark, identifier="council-history-entries")
        self.details = TextView(WidgetConfig("council-history-memo", focusable=True, tab_index=2), TextBuffer())
        self.details.set_wrap(TextWrap.WORD)
        self.details.set_selectable(True)
        self.hint = Label("")
        super().__init__(self.title, self.selection, self.details, self.hint, id="council-history")
        self.show_page(page)

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.keys = tuple(self.router.add_handler(self, kind, self._key, capture=True)
                          for kind in ("input.key.pressed", "input.text"))

    def on_unmount(self):
        if self.load_task is not None:
            self.load_task.cancel()
        for key in self.keys:
            self.router.remove_handler(key)
        super().on_unmount()

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            loop = asyncio.get_running_loop()
            if self.load_task is not None and self.memo is not None:
                self.hint.set_text("Wait for the current Council action")
            elif self.memo is None and not self.comparing:
                loop.call_soon(self.close, self)
            else:
                loop.call_soon(self.back)
        elif key == "d" and self.memo is None and not self.comparing and self.tree.focused_widget is self.selection:
            if self.load_task is None:
                if len(self.marked) >= 2:
                    self.selected = self.selection.cursor_key
                    self.load_task = asyncio.create_task(self._open_comparison(tuple(self.marked.values())))
                else:
                    self.hint.set_text("Mark at least two decisions with Space.")
        elif key in ("[", "]") and self.ballot_round is not None:
            number = self.ballot_round + (1 if key == "]" else -1)
            if 1 <= number <= len(self.memo["rounds"]):
                self._show_ballots(number, self.ballot_seat)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()

    def _focus_selection(self):
        if self.tree:
            self.tree.focus_manager.request_focus(self.selection, "council-history")

    def show_page(self, page, *, selected=None):
        self.page, self.memo = page, None
        self.linked_from.clear()
        self.comparing = False
        self.plan = None
        self.ballot_round = self.ballot_seat = None
        self.choosing_option = False
        self.title.set_text(f"Council history · {self.scope}")
        self.details.set_visibility(Visibility.HIDDEN)
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(0), Length.cells(1)])
        rows = []
        for decision in page["decisions"]:
            question = " ".join(plain_output(decision["question_preview"] or "Decision").split())
            ident = decision["id"]
            mark = "[x] " if ident in self.marked else ""
            rows.append({"id": ident, "label": f"{mark}{decision['state'].title()} · {question[:72]} · {ident[:8]}"})
        if len(self.cursors) > 1:
            rows.append({"id": "newer", "label": "Newer decisions"})
        if page["next_before"] is not None:
            rows.append({"id": "older", "label": "Older decisions"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        for position, row in enumerate(rows):
            if row["id"] == selected:
                self.selection.move_cursor(position)
                break
        if page["decisions"]:
            marked = f" · {len(self.marked)} marked" if self.marked else ""
            self.hint.set_text(f"Enter memo · Space marks · d compares{marked} · Esc chat")
        else:
            self.hint.set_text("No sealed decisions here · Esc returns to chat")
        self._focus_selection()

    def back(self):
        if self.plan is not None or self.choosing_option or self.ballot_round is not None:
            self._show_memo(self.memo, self.selected)
        elif self.linked_from:
            self._return_to_link()
        else:
            self.show_page(self.page, selected=self.selected)

    def _return_to_link(self):
        memo, identifier, self.memo_text, self.audits, self.audit_source, number, seat = self.linked_from.pop()
        self._show_memo(memo, identifier)
        if number is not None:
            self._show_ballots(number, seat, select_first=seat is not None)

    def _toggle_comparison_mark(self, key):
        if self.load_task is not None or self.memo is not None or self.comparing:
            return
        row = next((decision for decision in self.page["decisions"] if decision["id"] == key), None)
        if row is None or not row["rounds"]:
            return
        if key in self.marked:
            del self.marked[key]
        elif len(self.marked) < MAX_COMPARED_COUNCILS:
            self.marked[key] = f"{key}@{row['rounds']}"
        else:
            self.hint.set_text(f"Unmark a decision before selecting more than {MAX_COMPARED_COUNCILS}.")
            return
        self.show_page(self.page, selected=key)

    async def _open_comparison(self, selections):
        try:
            text = format_council_comparison(await self.compare(selections))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        else:
            self.comparing = True
            self.title.set_text("Compare council decisions")
            self.details.set_text(text)
            self.details.scroll_to_line(0)
            self.details.set_visibility(Visibility.VISIBLE)
            self.selection.model.replace_all([{"id": "back", "label": "Back to decisions"}])
            self.selection.move_cursor_edge(False)
            self.set_tracks([Length.cells(1), Length.cells(1), Length.fill(), Length.cells(1)])
            self.hint.set_text("↑/↓ scroll · Esc decisions")
            self.tree.focus_manager.request_focus(self.details, "council-comparison")
        finally:
            self.load_task = None

    def activate(self, key):
        if self.load_task is not None:
            return
        if key == "close":
            self.close(self)
        elif key == "back":
            self.back()
        elif key == "attach":
            self.add_to_draft(self, self.memo)
        elif key == "reuse-roster":
            self.reuse_roster(self, self.memo)
        elif key == "followups" and self.open_followups:
            self.open_followups(self, self.memo)
        elif key == "ballots":
            self._show_ballots(len(self.memo["rounds"]))
        elif key == "audit-source":
            council, number, seat = self.audit_source
            self._follow_memo(council, ballot=(number, seat))
        elif isinstance(key, str) and key.startswith("audit:"):
            self._follow_memo(key.removeprefix("audit:"))
        elif isinstance(key, str) and key.startswith("ballot:") and self.ballot_round is not None:
            self._show_ballots(self.ballot_round, int(key.partition(":")[2]))
        elif isinstance(key, str) and key.startswith("sources:") and self.memo is not None and self.open_evidence:
            self.open_evidence(self, self.memo, int(key.partition(":")[2]))
        elif key == "preview-plan":
            number = self.memo.get("recommendation")
            recommended = next((option["label"] for option in self.memo["options"] if option["number"] == number), None)
            if recommended is None:
                self._show_plan_choices()
            else:
                self.load_task = asyncio.create_task(self._open_plan(recommended))
        elif key == "choose-plan-option":
            self._show_plan_choices()
        elif self.choosing_option and isinstance(key, int):
            option = next(row["label"] for row in self.memo["options"] if row["number"] == key)
            self.load_task = asyncio.create_task(self._open_plan(option))
        elif key == "stage-plan":
            self.load_task = asyncio.create_task(self._update_plan(self.stage_plan))
        elif key == "accept-plan":
            self.load_task = asyncio.create_task(self._update_plan(self.accept_plan))
        elif key == "older":
            self.load_task = asyncio.create_task(self._load_page([*self.cursors, self.page["next_before"]]))
        elif key == "newer":
            self.load_task = asyncio.create_task(self._load_page(self.cursors[:-1]))
        else:
            self.load_task = asyncio.create_task(self._open_memo(key))

    async def _load_page(self, cursors):
        try:
            page = await self.read_page(cursors[-1])
            self.cursors = cursors
            self.show_page(page)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.load_task = None

    def _follow_memo(self, identifier, *, ballot=None):
        if self.linked_from and self.linked_from[-1][1] == identifier:
            self._return_to_link()
            if ballot is not None:
                self._show_audited_ballot(*ballot)
        else:
            self.load_task = asyncio.create_task(self._open_memo(identifier, linked=True, ballot=ballot))

    async def _open_memo(self, identifier, *, linked=False, ballot=None):
        try:
            memo = await self.read_memo(identifier)
            memo_text = await asyncio.to_thread(format_council_memo, memo)
            audits = await self.read_audits(identifier) if self.read_audits else []
            audit_source = None
            if self.read_audits and (origin := memo.get("ballot_audit_origin")):
                try:
                    matches = await self.read_audits(origin["council_id"], round_number=origin["round"])
                except ValueError:
                    matches = []
                if match := next((row for row in matches if row["council_id"] == identifier), None):
                    audit_source = origin["council_id"], origin["round"], match["seat"]
            if linked:
                self.linked_from.append((self.memo, self.selected, self.memo_text, self.audits, self.audit_source,
                                         self.ballot_round, self.ballot_seat))
            self.memo_text, self.audits, self.audit_source = memo_text, audits, audit_source
            self._show_memo(memo, identifier)
            if ballot is not None:
                self._show_audited_ballot(*ballot)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.load_task = None

    def _show_memo(self, memo, identifier):
        self.memo, self.selected = memo, identifier
        self.plan = None
        self.ballot_round = self.ballot_seat = None
        self.choosing_option = False
        rows = [{"id": "attach", "label": "Add decision to draft"}]
        if self.audit_source:
            rows.insert(0, {"id": "audit-source", "label": "Open audited ballot"})
        audit_rows, summary = self._audit_entries(self.audits)
        if self.audits:
            rows.append({"id": "ballots", "label": f"Inspect sealed ballots · {len(self.audits)} audits"})
            rows.extend(audit_rows)
        if self.preview_plan is not None and memo["status"] in {"advisory", "unresolved"}:
            rows.append({"id": "preview-plan", "label": "Preview as session plan"})
        if self.reuse_roster is not None:
            rows.append({"id": "reuse-roster", "label": "Reuse roster for a new question"})
        if self.open_evidence is not None:
            rows.extend(
                {"id": f"sources:{record['round']}", "label": f"Inspect round {record['round']} sources"}
                for record in reversed(memo["rounds"]) if any(seat["citations"] for seat in record["seats"])
            )
        if memo["rounds"] and not self.audits:
            rows.append({"id": "ballots", "label": "Inspect sealed ballots"})
        if self.open_followups:
            rows.append({"id": "followups", "label": "Polls · workgroups · evidence requests"})
        rows.append({"id": "back", "label": "Back" if self.linked_from else "Back to decisions"})
        self._show_details("Council decision memo", self.memo_text + summary, rows, "Tab to scroll memo · Esc goes back")

    def _show_audited_ballot(self, number, name):
        report = select_council_ballots(self.memo, round_number=number)
        seat = next((row["seat"] for row in report["seats"] if row["label"] == name), None)
        self._show_ballots(number, seat, select_first=False)

    def _show_ballots(self, number, seat=None, *, select_first=True):
        report = select_council_ballots(self.memo, round_number=number)
        options = {option["number"]: option["label"] for option in report["options"]}
        seats = report["seats"]
        position = next((i for i, row in enumerate(seats) if row["seat"] == seat), 0)
        vote = seats[position] if seats and (seat is not None or select_first) else None
        self.ballot_round, self.ballot_seat = number, vote["seat"] if vote else None
        rows = []
        for row in seats:
            stance = options.get(row["choice"], row["status"].replace("_", " "))
            label = f"Seat {row['seat']} · {row['label']} · {stance}" + (" · dissent" if row["dissent"] else "")
            rows.append({"id": f"ballot:{row['seat']}", "label": " ".join(plain_output(label).split())})
        if self.open_evidence is not None and any(row["citations"] for row in seats):
            rows.append({"id": f"sources:{number}", "label": f"Inspect round {number} sources"})
        audit_rows, summary = self._audit_entries(
            row for row in self.audits if row["round"] == number
            and (vote is None or row["seat"] in (None, vote["label"]))
        )
        rows.extend(audit_rows)
        rows.append({"id": "back", "label": "Back to memo"})
        detail = format_council_ballots({**report, "seats": [vote] if vote else seats}) + summary
        rounds = len(self.memo["rounds"])
        shortcut = "[/] rounds · " if rounds > 1 else ""
        self._show_details(f"Council ballots · round {number}/{rounds}", detail, rows,
                           f"Enter inspects seat · {shortcut}Tab reads · Esc memo")
        self.selection.move_cursor(position)

    @staticmethod
    def _audit_entries(audits):
        rows, lines = [], []
        for audit in audits:
            label = (f"Audit · round {audit['round']} · {audit['seat'] or 'seat unassigned'}"
                     f" · {audit['verdict'] or audit['status']}")
            label = " ".join(plain_output(label).split())
            lines.append(f"{label} · {audit['council_id']}")
            if audit["status"] != "unsealed":
                rows.append({"id": f"audit:{audit['council_id']}", "label": label})
        return rows, "\n\nBallot audits\n" + "\n".join(lines) if lines else ""

    def _show_plan_choices(self):
        self.choosing_option = True
        rows = [
            {"id": option["number"], "label": (
                ("Recommended · " if option["number"] == self.memo.get("recommendation") else "")
                + " ".join(plain_output(option["label"]).split())[:100]
            )}
            for option in self.memo["options"]
        ]
        rows.append({"id": "back", "label": "Back to memo"})
        self._show_details("Choose a council option", self.memo_text, rows, "Enter previews · Esc memo")

    async def _open_plan(self, option):
        try:
            self._show_plan(await self.preview_plan(self, self.memo["source"], option))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.load_task = None

    async def _update_plan(self, operation):
        try:
            self._show_plan(await operation(self, self.plan))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
        finally:
            self.load_task = None

    def _show_plan(self, plan):
        self.plan, self.choosing_option = plan, False
        if plan["state"] == "preview":
            if plan["plan_revision"] is None:
                destination = f"Session {plan['session']} · {plan['plan_state'].replace('_', ' ')}"
                stage = "Stage for plan review"
            else:
                destination = f"Session {plan['session']} · replace revision {plan['plan_revision']}"
                stage = "Replace plan for review"
            rows = [
                {"id": "stage-plan", "label": stage},
                {"id": "choose-plan-option", "label": "Choose another option"},
                {"id": "back", "label": "Back to memo"},
            ]
            self._show_details("Council plan preview", f"{destination}\n\n{plan['markdown']}",
                               rows, "Tab to scroll plan · Esc memo")
            return
        rows = [{"id": "close", "label": "Return to chat"}]
        if plan["state"] == "review":
            rows.append({"id": "accept-plan", "label": "Accept this plan revision"})
        self._show_details("Council session plan", format_plan(plan), rows, "Tab to scroll plan · Esc memo")

    def _show_details(self, title, text, rows, hint):
        self.title.set_text(title)
        self.details.set_text(plain_output(text))
        self.details.scroll_to_line(0)
        self.details.set_visibility(Visibility.VISIBLE)
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.set_tracks([Length.cells(1), Length.cells(min(len(rows), 5)), Length.fill(), Length.cells(1)])
        self.hint.set_text(hint)
        self._focus_selection()
