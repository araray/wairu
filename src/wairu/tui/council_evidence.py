"""Read-only evidence review for a sealed council round."""

from __future__ import annotations

import unicodedata

from avui.core import Rect
from avui.layout import Axis, Length
from avui.widget import WidgetConfig
from avui.widgets import Label, ListView, Stack, TextBuffer, TextBufferConfig, TextView, TextWrap

_FIELDS = {
    "rationale": "Rationale",
    "strongest_objection": "Objection",
    "verification": "Verification",
}
_UNAVAILABLE = {
    "withdrawn": "This path was outside the comparison grants.",
    "missing": "The granted path is missing at the compared commit.",
    "unverifiable": "The compared source could not be verified as bounded UTF-8 text.",
    "changed": "The original passage changed. Select replacement lines with --replace to compare them.",
    "ambiguous": "The original occurs at multiple positions. Select replacement lines with --replace.",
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
    def __init__(self, activate):
        super().__init__(WidgetConfig("council-claims", tab_index=1))
        self.activate = activate

    def activate_cursor(self):
        key = self.cursor_key
        if type(key) is not int:
            return False
        super().activate_cursor()
        self.activate(key)
        return True


class _Passages(Stack):
    def on_arrange(self, context, content: Rect):
        self.set_axis(Axis.HORIZONTAL if content.size.width >= 68 else Axis.VERTICAL)
        super().on_arrange(context, content)


class CouncilEvidence:
    def __init__(self, snapshot, close, *, draft=None):
        self.rows = snapshot["rows"]
        self.close = close
        self.draft = draft
        title = f"Council evidence · round {snapshot['round']} · seal {snapshot['seal_seq']}"
        if snapshot.get("mixed_sources"):
            title += " · Git and index"
        elif snapshot.get("original_index"):
            title += " · indexed source"
        self.title = Label(title)
        self.selection = _ClaimList(self.select)
        self.details = _text("council-claim-detail", 2)
        self.original = _text("council-original-passage", 3)
        self.proposed = (
            None if snapshot.get("recorded_only") else _text("council-proposed-passage", 4)
        )
        self.selected = None
        panes = [self.original]
        if self.proposed is not None:
            panes.append(self.proposed)
        self.panes = _Passages(*panes)
        self.panes.set_gap(1)
        self.panes.set_tracks([Length.fill()] * len(panes))
        self.root = Stack(
            self.title,
            self.selection,
            self.details,
            self.panes,
            Label("↑↓ Choose · Enter opens · Tab to read · End for actions"),
            id="council-evidence",
        )
        self.actions = []
        items = []
        for index, row in enumerate(self.rows):
            field = _FIELDS.get(row.get("field"), "Passage")
            outcome = row.get("claim_status", row["entry_status"])
            origin = {"git": "Git", "index": "Index"}.get(row.get("origin"))
            rank = ", ".join(f"rank {hit['rank']}" for hit in row.get("search_hits", []))
            label = " · ".join(part for part in (row["seat"], origin, field, outcome, rank) if part)
            items.append({"id": index, "label": _display(label)})
        if draft and snapshot["refresh_arguments"]:
            self.actions.append(
                ("Draft source refresh", lambda: draft(snapshot["refresh_arguments"]))
            )
        self.actions.append(("Return to chat" if draft else "Close evidence", close))
        items.extend(
            {"id": index, "label": label}
            for index, (label, _) in enumerate(self.actions, len(self.rows))
        )
        self.selection.model.replace_all(items)
        self.selection.move_cursor_edge(False)
        self.root.set_tracks(
            [
                Length.cells(1),
                Length.cells(min(5, len(items))),
                Length.cells(4),
                Length.fill(),
                Length.cells(1),
            ]
        )
        self.snapshot = snapshot
        if self.rows:
            self.select(0)
        else:
            self.details.set_text("The selected round has no delivered or cited passages.")

    def select(self, index):
        if index >= len(self.rows):
            self.actions[index - len(self.rows)][1]()
            return
        self.selected = index
        row = self.rows[index]
        details = [
            f"{row['seat']} · {_FIELDS.get(row.get('field'), 'Passage')} · "
            f"{'vote needs review' if row['needs_review'] else row['ballot_status']}"
        ]
        if quote := row.get("quote"):
            details.append(f"Quote [{quote['start']}, {quote['end']}) · {quote['text']}")
            if row["in_successor"]:
                span = row["proposed_quote"]
                details.append(f"Quote in the proposed passage [{span['start']}, {span['end']})")
            elif not self.snapshot.get("recorded_only"):
                details.append("Quote absent from the proposed passage")
        if statement := row.get("statement"):
            details.append(f"Ballot · {statement}")
        if role := row.get("role"):
            details.append(
                f"Role · {role['name']} {role['version']} · {role['layer']} · {role['id']}"
            )
        if carried := row.get("carried_from"):
            details.append(f"Ballot carried from round {carried['round']}")
        for read in row.get("worker_reads", []):
            details.append(
                f"Worker {read['member']} · generation {read['generation']} · "
                f"{read['batch']}/{read['id']}"
            )
        for hit in row.get("search_hits", []):
            details.append(f"Search rank {hit['rank']} · {hit['search_id']}")
            details.append(f"Search index {hit['index']['id']}")
        if original := row.get("original"):
            if original.get("chunk_id") is not None:
                details.append(f"Index chunk {original['chunk_id']}")
                details.append(f"Verified selection {original['selection_sha256']}")
        details.append(f"Entry {row['entry_id']}")
        if self.snapshot.get("original_index") and row.get("origin") != "git":
            index = self.snapshot["original_index"]
            details.append(f"Original index {index['id']} · {index['seal_scope']}")
            if successor := self.snapshot.get("compared_index"):
                details.append(f"Compared index {successor['id']} · {successor['seal_scope']}")
        else:
            details.extend(
                (
                    f"Original commit {self.snapshot['original_commit']}",
                    f"Compared commit {self.snapshot['compared_commit'] or 'no current source grant'}",
                )
            )
        if digest := self.snapshot["comparison_sha256"]:
            details.append(f"Comparison {digest}")
        else:
            details.append("Archived passage from the sealed round")
        self.details.set_text(_display("\n".join(details)))
        self.details.scroll_document(False)
        self._passage(self.original, "Original", row, row.get("quote"))
        if self.proposed is not None:
            self._passage(self.proposed, "Proposed", row, row.get("proposed_quote"))

    @staticmethod
    def _passage(view, title, row, quote):
        passage = row.get(title.lower())
        status = row["entry_status"]
        if not passage:
            text = (
                f"{title} · {status}\n{_UNAVAILABLE.get(status, 'No passage in this comparison.')}"
            )
            view.set_text(text)
            view.scroll_document(False)
            return
        coordinates = "chunk bytes" if passage.get("chunk_id") is not None else "bytes"
        location = f"{passage['source']} · {coordinates} [{passage['start']}, {passage['end']})"
        header = f"{title} · {status}\n{location}"
        content = passage["text"]
        if quote:
            # Decode byte slices before adding display labels or escaping terminal controls.
            raw = content.encode()
            start, end = (quote[k] - passage["start"] for k in ("start", "end"))
            content = (
                raw[:start].decode() + "⟦" + raw[start:end].decode() + "⟧" + raw[end:].decode()
            )
        view.set_text(_display(header + "\n" + content))
        view.scroll_document(False)
