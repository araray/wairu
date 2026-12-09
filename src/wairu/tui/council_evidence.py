"""Read-only evidence review for a sealed council round."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import unicodedata
from functools import partial

from avui.core import Rect, Visibility
from avui.layout import Axis, Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListView, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

from wairu.sessions.swarm_reads import read_confirmation_label
from wairu.tui.worker_read_view import WorkerReadDialog

_FIELDS = {
    "rationale": "Rationale",
    "strongest_objection": "Objection",
    "verification": "Verification",
}
_UNAVAILABLE = {
    "withdrawn": "This path was outside the comparison grants.",
    "missing": "The granted path is missing at the compared commit.",
    "unverifiable": "The compared source could not be verified as bounded UTF-8 text.",
    "changed": "The original passage changed. Use --replace to compare a replacement.",
    "ambiguous": "The original occurs at multiple positions. Use --replace to compare a replacement.",
}
_UNAVAILABLE_JSON = {
    "missing": "The granted file or JSON value is missing at the compared revision.",
    "unverifiable": "The compared source could not be verified as bounded UTF-8 JSON.",
    "changed": "The JSON value changed. Use --replace ENTRY_ID=#POINTER to compare a replacement value.",
}


def _display(value: str) -> str:
    """Render quoted text without letting source bytes control the terminal."""
    return "".join(
        char if char in "\n\t" or unicodedata.category(char)[0] != "C" else repr(char)[1:-1]
        for char in value
    )


def _text(identifier, tab_index):
    buffer = TextBuffer(TextBufferConfig(max_lines=65_537, max_line_bytes=400_000))
    view = TextView(WidgetConfig(identifier, focusable=True, tab_index=tab_index), buffer)
    view.set_wrap(TextWrap.WORD)
    view.set_selectable(True)
    return view


class _ClaimList(ListView):
    def __init__(self, activate, pin):
        super().__init__(WidgetConfig("council-claims", tab_index=1))
        self.activate = activate
        self.pin = pin

    def activate_cursor(self):
        key = self.cursor_key
        if type(key) is not int:
            return False
        super().activate_cursor()
        self.activate(key)
        return True

    def toggle_selection(self):
        key = self.cursor_key
        if type(key) is int and self.pin(key):
            return True
        return super().toggle_selection()

    def type_ahead(self, text):
        if text == " ":
            return self.toggle_selection()
        return super().type_ahead(text)


class _Passages(Stack):
    def on_arrange(self, context, content: Rect):
        self.set_axis(Axis.HORIZONTAL if content.size.width >= 68 else Axis.VERTICAL)
        super().on_arrange(context, content)


class CouncilEvidence:
    def __init__(self, snapshot, close, *, draft=None, compare=None, selected_entry=None, close_label=None):
        self.snapshot = snapshot
        self.compare = compare
        self.rows = snapshot["rows"]
        self.claim_indexes = {
            row["claim_id"]: i for i, row in enumerate(self.rows) if "claim_id" in row
        }
        pair = snapshot.get("claim_pair")
        self.pinned_claim = pair[0] if pair else None
        self.claim_pair = None
        title = f"Council evidence · round {snapshot['round']} · seal {snapshot['seal_seq']}"
        if snapshot.get("research_sources"):
            title += " · archived web evidence"
        elif snapshot.get("mixed_sources"):
            title += " · Git and index"
        elif snapshot.get("original_index"):
            title += " · indexed source"
        self.title = Label(title)
        self.selection = _ClaimList(self.select, self.pin)
        self.details = _text("council-claim-detail", 2)
        self.original = _text("council-original-passage", 3)
        self.counterpart = _text("council-proposed-passage", 4)
        self.proposed = None if snapshot.get("recorded_only") else self.counterpart
        self.selected = None
        self.panes = _Passages(self.original, self.counterpart)
        self.worker_read = WorkerReadDialog()
        self.read_task = None
        self.row_actions = []
        instructions = "↑↓ Choose · Enter opens · Tab to read · End for actions"
        if len(self.claim_indexes) >= 2:
            instructions = "↑↓ Choose · Space pin/clear · Enter opens · Tab to read"
        if snapshot.get("stranded_rationale_requirements"):
            instructions = "Refresh requires an explicit replacement for each missing required passage"
        self.root = Stack(
            self.title,
            self.selection,
            self.details,
            self.panes,
            Label(instructions),
            self.worker_read,
            id="council-evidence",
        )
        self.actions = []
        if draft and snapshot["refresh_arguments"]:
            self.actions.append(
                ("Draft source refresh", lambda: draft(snapshot["refresh_arguments"]))
            )
        self.actions.append((close_label or ("Return to chat" if draft else "Close evidence"), close))
        self._populate()
        self.selection.move_cursor_edge(False)
        if pair:
            self.selection.move_cursor(1)
            self.select(self.claim_indexes[pair[1]])
        elif self.rows:
            start = next((i for i, row in enumerate(self.rows) if row["entry_id"] == selected_entry), 0)
            if start:
                self.selection.move_cursor(start)
            self.select(start)
        else:
            self.details.set_text("The selected round has no delivered or cited passages.")
            self._show_counterpart(False)

    def _populate(self):
        items = []
        for index, row in enumerate(self.rows):
            field = _FIELDS.get(row.get("field"), "Passage")
            outcome = row.get("claim_status", row["entry_status"])
            origin = {"git": "Git", "workspace": "Workspace", "index": "Index", "research": "Web archive"}.get(
                row.get("origin")
            )
            rank = ", ".join(f"rank {hit['rank']}" for hit in row.get("search_hits", []))
            findings = "Linked finding" if row.get("blind_findings") else ""
            marker = "Pinned" if self.pinned_claim and self.pinned_claim == row.get("claim_id") else ""
            label = " · ".join(part for part in (row["seat"], origin, field, outcome, rank, findings, marker) if part)
            items.append({"id": index, "label": _display(label)})
        items.extend(
            {"id": index, "label": label}
            for index, (label, _) in enumerate(self.row_actions + self.actions, len(self.rows))
        )
        self.selection.model.replace_all(items)
        self.root.set_tracks([Length.cells(1), Length.cells(min(5, len(items))), Length.cells(4), Length.fill(),
                              Length.cells(1), Length.cells(0)])

    def _update_row_actions(self, *rows):
        actions = []
        offered = set()
        comparison = self.snapshot.get("replacement_preview_arguments")
        for row in rows:
            for read in row.get("worker_reads", []):
                label = _display(f"Open {row['seat']}'s worker {read['member']} read · {read['id'][:8]}")
                actions.append((label, partial(self._open_worker_read, row, read)))
            entry_id = row["entry_id"]
            if (self.compare and comparison and entry_id not in offered
                    and row["entry_status"] == "changed" and "json_pointer" in row):
                replacement = f"{entry_id}=#{row['json_pointer']}"
                if replacement.isprintable():
                    offered.add(entry_id)
                    arguments = [*comparison, "--replace", replacement]
                    for claim in self.snapshot.get("claim_pair", ()):
                        arguments.extend(("--claim", claim))
                    label = "Preview changed JSON value" if len(rows) == 1 else f"Preview {row['seat']}'s changed JSON value"
                    actions.append((_display(label), partial(self.compare, arguments, entry_id)))
        if actions != self.row_actions:
            self.row_actions = actions
            self._populate()

    def comparison_error(self, problem):
        self._show(self.details, f"Could not compare the changed JSON value. {problem}")

    def _open_worker_read(self, row, read):
        if self.read_task is None or self.read_task.done():
            self.read_task = asyncio.create_task(self._inspect_worker_read(row, read))

    async def _inspect_worker_read(self, row, read):
        from wairu.sessions.council_sources import inspect_claim_worker_read

        try:
            report = await asyncio.to_thread(inspect_claim_worker_read, row, read)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.worker_read.display_error(str(exc))
        else:
            self.worker_read.display_read(report)

    def pin(self, index):
        if index >= len(self.rows) or len(self.claim_indexes) < 2:
            return False
        claim = self.rows[index].get("claim_id")
        if claim is None:
            return False
        self.pinned_claim = None if claim == self.pinned_claim else claim
        self._populate()
        self.select(index)
        return True

    def select(self, index):
        if index >= len(self.rows):
            (self.row_actions + self.actions)[index - len(self.rows)][1]()
            return
        self.selected = index
        row = self.rows[index]
        claim = row.get("claim_id")
        if self.pinned_claim and claim and claim != self.pinned_claim:
            left = self.rows[self.claim_indexes[self.pinned_claim]]
            self._update_row_actions(left, row)
            self.claim_pair = (self.pinned_claim, claim)
            self._show_counterpart(True)
            self._show(self.details, "Compare claims\nEnter on the pinned claim to inspect its source.")
            self._show(self.original, self._claim_text(left))
            self._show(self.counterpart, self._claim_text(row))
            return
        self.claim_pair = None
        self._update_row_actions(row)
        self._show_counterpart(self.proposed is not None)
        details = [
            self._heading(row),
        ]
        if self.pinned_claim:
            details.append("Pinned claim · choose another claim and press Enter.")
        if quote := row.get("quote"):
            details.append(f"Quote [{quote['start']}, {quote['end']}) · {quote['text']}")
            if row["in_successor"]:
                span = row["proposed_quote"]
                details.append(f"Quote in the proposed passage [{span['start']}, {span['end']})")
            elif not self.snapshot.get("recorded_only"):
                details.append("Quote absent from the proposed passage")
        if statement := row.get("statement"):
            details.append(f"Ballot · {statement}")
        details.extend(self._provenance(row))
        details.append(f"Entry {row['entry_id']}")
        if digest := self.snapshot["comparison_sha256"]:
            details.append(f"Comparison {digest}")
        else:
            details.append("Archived passage from the sealed round")
        self._show(self.details, "\n".join(details))
        self._show(self.original, self._passage("Original", row, row.get("quote")))
        if self.proposed is not None:
            self._show(self.proposed, self._passage("Proposed", row, row.get("proposed_quote")))

    @staticmethod
    def _heading(row):
        field = _FIELDS.get(row.get("field"), "Passage")
        status = "vote needs review" if row["needs_review"] else row["ballot_status"]
        if "stance" in row:
            stance = row["stance"]
            status = f"{stance or 'Abstained'} · {status}"
        return f"{row['seat']} · {field} · {status}"

    def _provenance(self, row):
        details = []
        if row.get("rationale_required"):
            details.append("Required rationale passage")
        if "json_pointer" in row and "original" not in row:
            details.append("JSON Pointer " + json.dumps(row["json_pointer"], ensure_ascii=True))
        if role := row.get("role"):
            details.append(
                f"Role · {role['name']} {role['version']} · {role['layer']} · {role['id']}"
            )
        if carried := row.get("carried_from"):
            details.append(f"Ballot carried from round {carried['round']}")
        for finding in row.get("blind_findings", ()):
            details.append(f"Finding · {finding}")
        for read in row.get("worker_reads", []):
            origin = f"Worker {read['member']} · generation {read['generation']}"
            address = f"{read['batch']}/{read['id']}"
            if (confirmation := read_confirmation_label(read)) != "confirmed":
                details.extend((f"{origin} · {confirmation}", address))
            else:
                details.append(f"{origin} · {address}")
        for hit in row.get("search_hits", []):
            details.append(f"Search rank {hit['rank']} · {hit['search_id']}")
            details.append(f"Search index {hit['index']['id']}")
        for hit in row.get("code_receipts", []):
            details.append(f"Code receipt {hit['sha256']} · hit #{hit['rank']}")
        if original := row.get("original"):
            if proof := original.get("research"):
                scope = proof.get("batch", "conversation")
                details.append(f"Archived research · {scope}/{proof['turn']}/#{proof['result']}")
                details.append(f"Snapshot {proof['snapshot_id']} · extraction [{proof['text_start']}, {proof['text_end']})")
            elif original.get("chunk_id") is not None:
                details.append(f"Index chunk {original['chunk_id']}")
                details.append(f"Verified selection {original['selection_sha256']}")
                if index := self.snapshot.get("original_index"):
                    details.append(f"Original index {index['id']} · {index['seal_scope']}")
                if successor := self.snapshot.get("compared_index"):
                    details.append(f"Compared index {successor['id']} · {successor['seal_scope']}")
            elif commit := original.get("commit") or self.snapshot.get("original_commit"):
                details.append(f"Original commit {commit}")
                if successor := self.snapshot.get("compared_commit"):
                    details.append(f"Compared commit {successor}")
        return details

    def _claim_text(self, row):
        lines = [self._heading(row)]
        if quote := row.get("quote"):
            lines.append(f"Quote [{quote['start']}, {quote['end']}) · {quote['text']}")
        if statement := row.get("statement"):
            lines.append(f"Ballot · {statement}")
        if "claim_status" in row:
            lines.append(f"Claim comparison · {row['claim_status']}")
        lines.append(self._passage("Original", row, quote, revision=True))
        if not self.snapshot.get("recorded_only"):
            lines.append(self._passage("Proposed", row, row.get("proposed_quote"), revision=True))
        lines.extend(self._provenance(row))
        return "\n".join(lines)

    def _show_counterpart(self, visible):
        self.counterpart.set_visibility(Visibility.VISIBLE if visible else Visibility.COLLAPSED)
        if not visible:
            self.counterpart.set_text("")
        self.panes.set_gap(1 if visible else 0)
        self.panes.set_tracks([Length.fill()] * (2 if visible else 1))

    @staticmethod
    def _show(view, text):
        view.set_text(_display(text))
        view.scroll_document(False)

    @staticmethod
    def _passage(title, row, quote, *, revision=False):
        passage = row.get(title.lower())
        status = row["entry_status"]
        if not passage:
            hint = _UNAVAILABLE_JSON.get(status) if "json_pointer" in row else None
            return f"{title} · {status}\n{hint or _UNAVAILABLE.get(status, 'No passage in this comparison.')}"
        coordinates = "chunk bytes" if passage.get("chunk_id") is not None else "bytes"
        location = f"{passage['source']} · {coordinates} [{passage['start']}, {passage['end']})"
        header = f"{title} · {status}\n{location}"
        if "json_pointer" in passage:
            header += "\nJSON Pointer " + json.dumps(passage["json_pointer"], ensure_ascii=True)
        if revision:
            header += f"\nRevision {passage['revision']}"
        content = passage["text"]
        if quote:
            # Decode byte slices before adding display labels or escaping terminal controls.
            raw = content.encode()
            start, end = (quote[k] - passage["start"] for k in ("start", "end"))
            content = (
                raw[:start].decode() + "⟦" + raw[start:end].decode() + "⟧" + raw[end:].decode()
            )
        return header + "\n" + content
