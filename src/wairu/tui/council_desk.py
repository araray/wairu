"""Local council records and a preview-only editor for named follow-up polls."""

import asyncio
import shlex
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import Label, Stack, TextInput, TextView, TextWrap

from wairu.host.job_access import plain_output
from wairu.sessions.council_evidence_requests import read_requests
from wairu.sessions.council_polls import list_polls
from wairu.sessions.council_workgroups import read_workgroups
from wairu.sessions.journal import default_journal
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.tui.trace_browser import TraceEntryList

TABS = ("polls", "workgroups", "requests", "records")
RECORDS = (
    ("show", "Decision or pending receipts"),
    ("ballots", "Sealed ballots and dissent"),
    ("audits", "Ballot audits"),
    ("usage", "Spend and token coverage"),
)
BROWSE = "1 Polls   2 Workgroups   3 Requests   4 Records   R Refresh"
READERS = {"polls": list_polls, "workgroups": read_workgroups, "requests": read_requests}


@dataclass(frozen=True)
class Entry:
    label: str
    detail: str
    action: tuple[str, str] | None = None
    group: str | None = None


def ballot_overview(report):
    """Count recorded votes only. Outcome and quorum belong to the Council."""
    rows = list(zip(report["options"], report["votes"], strict=True))
    if any(type(count) is not int or count < 0 for _, count in rows):
        raise ValueError("The sealed tally contains an invalid count")
    total = sum(report["votes"])
    lines = [
        f"Round {report['round']}   /   Seal #{report['seal_seq']}   /   {total} votes counted",
        report["question"],
        "",
    ]
    for option, count in rows:
        filled = round(16 * count / total) if total else 0
        bar = "■" * filled + "·" * (16 - filled)
        lines.append(f"  {bar}  {count:>3}   {option['label']}")
    return "\n".join(lines)


def read_entries(workspace, parent, tab):
    from wairu.cli.commands.council import _format_workgroups, format_evidence_requests

    if tab == "records":
        return [
            Entry(
                label,
                f"{label}\n\nCouncil  {parent}\nEnter reads the saved record.",
                (name, parent),
            )
            for name, label in RECORDS
        ]
    rows = READERS[tab](default_journal(), workspace, parent)
    if tab == "workgroups":
        return [
            Entry(
                f"{row['name']}  ·  revision {row['revision']}  ·  {len(row['seats'])} seats",
                _format_workgroups(row),
                group=row["name"],
            )
            for row in rows
        ]
    if tab == "requests":
        return [
            Entry(
                f"{row['seat']}  ·  {row['kind']}  ·  {row.get('state', 'open')}",
                format_evidence_requests([row])
                + "\n\nUse --answer-request with a fresh citation and an explicit seat grant.",
            )
            for row in rows
        ]
    entries = []
    for row in rows:
        plan, child = row["poll"], row["council_id"]
        lines = [f"Poll  {child}", f"Parent seal  #{plan['seal']}", f"Plan  {plan['sha256']}"]
        if group := plan.get("workgroup"):
            lines.append(f"Workgroup  {group['name']} · revision {group['revision']}")
        if plan.get("budget"):
            lines.append(f"Budget  {plan['budget']}")
        lines.extend(
            [
                "",
                "Independent voters",
                *(f"  {v['name']}  ·  {v['target']}" for v in plan["voters"]),
            ]
        )
        lines.extend(
            ["", "Enter reads the child memo or pending receipts. B opens sealed ballots."]
        )
        entries.append(
            Entry(
                f"{row['state'].upper()}  ·  {plan['name']}  ·  {len(plan['voters'])} voters",
                "\n".join(lines),
                ("show", child),
            )
        )
    return entries


@dataclass(frozen=True)
class PollDraft:
    parent: str
    name: str
    question: str
    options: tuple[str, ...]
    voters: tuple[str, ...]
    group: str | None
    reuse: bool

    async def preview(self, session):
        from wairu.cli.commands.council import _format_poll_preview, poll_options

        if (
            not self.name
            or not self.question
            or not 2 <= len(self.options) <= 12
            or not all(self.options)
        ):
            raise ValueError("Give the poll a name, question and 2 to 12 options separated by |.")
        if self.group and self.voters:
            raise ValueError("The workgroup supplies its own electorate.")
        # The canonical admission path checks the closed parent, route pins,
        # evidence scope and voter identities. No launch occurs in this view.
        result = await poll_options(
            parent=self.parent,
            name=self.name,
            question=self.question,
            question_file=None,
            option=list(self.options),
            voter=list(self.voters),
            workgroup=self.group,
            reuse_evidence=self.reuse,
            preview_only=True,
            session=session,
        )
        args = ["/council", "poll", self.parent, self.name, f"--question={self.question}"]
        args.extend(f"--option={option}" for option in self.options)
        args.extend(f"--voter={voter}" for voter in self.voters)
        if self.group:
            args.append(f"--workgroup={self.group}")
        if self.reuse:
            args.append("--reuse-evidence")
        args.extend(("--expect-plan", result["poll"]["sha256"]))
        return _format_poll_preview(result), shlex.join(args)


class _Choices(TraceEntryList):
    def __init__(self, desk):
        self.desk = desk
        super().__init__(desk.open_record, identifier="council-desk-entries")

    def type_ahead(self, inserted):
        changed = super().type_ahead(inserted)
        if changed:
            self.desk.describe()
        return changed

    def move_cursor(self, delta):
        changed = super().move_cursor(delta)
        if changed:
            self.desk.describe()
        return changed

    def move_cursor_edge(self, end):
        changed = super().move_cursor_edge(end)
        if changed:
            self.desk.describe()
        return changed


class CouncilDesk(Stack):
    def __init__(self, session, parent, tab, close):
        self.session = session
        self.parent_id = parent
        self.workspace = str(Path.cwd().resolve())
        self.tab = tab
        self.close = close
        self.entries = []
        self.mode = "browse"
        self.task = None
        self.group = self.command = None
        self.reuse = False
        self.record_id = None
        self.heading = Label(WidgetConfig("council-desk-title", style_role="next-activity"))
        self.tabs = Label(WidgetConfig("council-desk-tabs", style_role="next-hints"))
        self.choices = _Choices(self)
        self.body = TextView(WidgetConfig("council-desk-body", focusable=True, tab_index=2))
        self.body.set_wrap(TextWrap.WORD)
        self.body.set_selectable(True)
        self.hint = Label(WidgetConfig("council-desk-hint", style_role="next-hints"))
        self.fields = []
        form = []
        for index, label in enumerate(
            (
                "Poll name",
                "Question",
                "Options   ·   separate choices with |",
                "Voting seats   ·   space-separated names or leave empty for the roster",
            )
        ):
            field = TextInput(
                WidgetConfig(f"poll-field-{index}", tab_index=3 + index, style_role="next-input")
            )
            field.set_max_length(4096)
            self.fields.append(field)
            caption = Label(WidgetConfig(f"poll-caption-{index}", style_role="next-hints"))
            caption.set_text(label)
            form.extend((caption, field))
        self.form = Stack(*form, id="poll-fields")
        self.form.set_tracks([Length.cells(1)] * len(form))
        super().__init__(
            self.heading,
            self.tabs,
            self.choices,
            self.form,
            self.body,
            self.hint,
            id="council-desk",
        )
        self._layout()

    def _layout(self):
        browse, edit = self.mode == "browse", self.mode == "edit"
        self.choices.set_visibility(Visibility.VISIBLE if browse else Visibility.HIDDEN)
        self.form.set_visibility(Visibility.VISIBLE if edit else Visibility.HIDDEN)
        self.set_tracks(
            [
                Length.cells(1),
                Length.cells(1),
                Length.cells(min(len(self.entries), 6) if browse else 0),
                Length.cells(8 if edit else 0),
                Length.fill(),
                Length.cells(1),
            ]
        )
        label = {"edit": "New poll", "preview": "Review poll", "record": "Saved record"}.get(
            self.mode, self.tab.title()
        )
        if self.mode == "tally":
            label = "Sealed ballots"
        self.heading.set_text(
            f"COUNCIL   /   {label.upper()}     {self.record_id or self.parent_id}"
        )
        if browse:
            self.tabs.set_text(BROWSE)
            ballots = "B ballots · " if self.tab == "polls" and self.entries else ""
            self.hint.set_text(f"Enter inspect · {ballots}N new poll · Tab scroll · Esc back")
        elif edit:
            electorate = f"Group {self.group}" if self.group else "Parent seats"
            self.tabs.set_text(
                f"{plain_output(redact_known_secrets(electorate))}   /   Prior evidence {'on' if self.reuse else 'off'}"
            )
            self.hint.set_text("Tab field · F2 reuse evidence · Enter preview · Esc back")
        elif self.mode == "preview":
            self.tabs.set_text("PREVIEW    No ballots requested. Launch can incur charges.")
            self.hint.set_text("S stage in composer · Esc edit · Scroll to check voters and scope")
        elif self.mode == "tally":
            self.tabs.set_text(
                "VOTE SHARE    Counted ballots only · See the recorded outcome below"
            )
            self.hint.set_text("Arrows scroll to dissent and receipts · Esc back")
        else:
            self.tabs.set_text("Read-only   /   Saved Council evidence")
            self.hint.set_text("Arrows scroll · Esc returns to the selected row")
        if self.mounted:
            target = self.choices if browse else self.fields[0] if edit else self.body
            self.tree.focus_manager.request_focus(target, "council-desk")

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.handlers = tuple(
            self.router.add_handler(self, kind, self._key, capture=True)
            for kind in ("input.key.pressed", "input.text", "input.paste")
        )
        self._start(self._load)

    def on_unmount(self):
        if self.task:
            self.task.cancel()
        for handler in self.handlers:
            self.router.remove_handler(handler)
        super().on_unmount()

    def _start(self, operation, *args):
        self.hint.set_text("Checking local records…   Esc cancel")
        self.task = asyncio.create_task(self._run(operation, *args))
        self.task.add_done_callback(self._settled)

    def _settled(self, task):
        if self.task is task:
            self.task = None

    async def _run(self, operation, *args):
        try:
            if str(Path.cwd().resolve()) != self.workspace:
                raise ValueError("Workspace changed. Reopen the Council.")
            await operation(*args)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
            if self.mounted:
                self._body(str(exc))
                self.hint.set_text("Unable to complete review · Esc back")

    def _body(self, text):
        self.body.set_text(plain_output(redact_known_secrets(text)))
        self.body.scroll_to_line(0)

    async def _load(self):
        self.entries = []
        self.choices.model.replace_all([])
        self._layout()
        self.hint.set_text("Reading local records…   Esc cancel")
        self._body("")
        entries = await asyncio.to_thread(read_entries, self.workspace, self.parent_id, self.tab)
        if self.mounted:
            self.entries = entries
            self.choices.model.replace_all(
                [
                    {"id": i, "label": plain_output(redact_known_secrets(row.label))}
                    for i, row in enumerate(entries)
                ]
            )
            self.choices.move_cursor_edge(False)
            self.describe()
            self._layout()

    def selected_entry(self):
        index = self.choices.cursor_key
        return (
            self.entries[index]
            if isinstance(index, int) and 0 <= index < len(self.entries)
            else None
        )

    def describe(self):
        row = self.selected_entry()
        self._body(
            row.detail
            if row
            else f"No {self.tab} recorded here.\n\nN prepares a follow-up poll for a sealed parent."
        )

    def open_record(self, index):
        if self.task is None and (row := self.selected_entry()) and row.action:
            self._start(self._read, *row.action)
        elif self.task is None:
            self.describe()

    async def _read(self, verb, target):
        from wairu.cli.commands.council import council_command

        if verb == "ballots":
            from wairu.sessions.council_memo import format_council_ballots, read_council_ballots

            report = await asyncio.to_thread(
                read_council_ballots, default_journal(), self.workspace, target
            )
            result = ballot_overview(report) + "\n\n" + format_council_ballots(report)
        else:
            result = await council_command(self.session, shlex.join([verb, target]))
        if self.mounted:
            self.record_id = target
            self.mode = "tally" if verb == "ballots" else "record"
            self._layout()
            self._body(result)

    def _edit(self):
        self.mode = "edit"
        self.command = None
        self._layout()
        self._body(
            "A preview checks the parent seal, voters, routes and grants locally.\n"
            "Use the typed poll command for a new evidence packet or a linked request."
        )

    async def _preview(self):
        name, question, options, voters = (field.value.strip() for field in self.fields)
        draft = PollDraft(
            self.parent_id,
            name,
            question,
            tuple(part.strip() for part in options.split("|")),
            tuple(shlex.split(voters)),
            self.group,
            self.reuse,
        )
        text, command = await draft.preview(self.session)
        if self.mounted:
            self.command = command
            self.mode = "preview"
            self._layout()
            self._body(text)

    def back(self):
        if not self.mounted:
            return
        if self.task is not None:
            self.task.cancel()
            self.hint.set_text("Review cancelled · Esc back")
        elif self.mode == "preview":
            self._edit()
        elif self.mode != "browse":
            self.mode = "browse"
            self.record_id = None
            self._layout()
            self.describe()
        else:
            self.close(self, None)

    def _key(self, context):
        event = context.event
        key = event.payload.get("text" if event.type == "input.text" else "key")
        if key in ("Esc", "Escape"):
            asyncio.get_running_loop().call_soon(self.back)
        elif self.task is not None:
            pass
        elif self.mode == "edit" and key == "F2":
            self.reuse = not self.reuse
            focus = self.tree.focused_widget
            self._layout()
            self.tree.focus_manager.request_focus(focus, "toggle-evidence")
        elif self.mode == "edit" and key == "Enter":
            self._start(self._preview)
        elif self.mode == "preview" and key in ("s", "S"):
            asyncio.get_running_loop().call_soon(self.close, self, self.command)
        elif self.mode != "browse":
            return
        elif key in ("1", "2", "3", "4", "r", "R"):
            if key in "1234":
                self.tab = TABS[int(key) - 1]
            self._start(self._load)
        elif key in ("b", "B") and self.tab == "polls":
            entry = self.selected_entry()
            if entry and entry.action:
                self._start(self._read, "ballots", entry.action[1])
        elif key in ("n", "N"):
            entry = self.selected_entry()
            self.group = entry.group if entry else None
            self._edit()
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
