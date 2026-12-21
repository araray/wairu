"""Search public command metadata. Never invoke a handler or a dynamic completer."""

import asyncio
import re

from avui.text import GraphemeIndex, grapheme_count

from .inspector import Inspector, Row, clean, line

# A path, a multiline draft or arguments must never become a search or replacement.
PREFIX = re.compile(r"/[\w.?-]*")


class CommandBrowser(Inspector):
    title_width = 19

    def __init__(self, registry, close, draft, editable):
        super().__init__("command-browser", close, search=True)
        self.draft = draft
        text = draft[0]
        self.can_stage = editable and (not text or bool(PREFIX.fullmatch(text)))
        self.specs = {}
        self.index = []
        for spec in registry.specs() if registry else ():
            name = spec.name
            if (
                not name
                or name.startswith("/")
                or any(c.isspace() or not c.isprintable() for c in name)
            ):
                continue
            if line(name) != name:
                continue
            self.specs[name] = spec
            aliases = "  ".join("/" + a for a in spec.aliases)
            options = "  ·  ".join(spec.options)
            help_text = clean(spec.help).strip() or "No help supplied."
            fields = [f"/{name}     {line(spec.source)}", "", help_text]
            if aliases:
                fields.extend(["", "Aliases   " + line(aliases)])
            if options:
                fields.extend(["", "Options   " + line(options)])
            row = Row("/" + name, help_text.splitlines()[0], "\n".join(fields), name)
            names = tuple(line(n).casefold() for n in (name, *spec.aliases))
            self.index.append((names, row.detail.casefold(), row))
        self.query.set_placeholder("Search commands, aliases, options and help…")
        self.query.set_max_length(256)
        if self.can_stage:
            self.query.set_value(text[1:])
            self.query.set_cursor(GraphemeIndex(grapheme_count(self.query.value)))
        self.query.value_property.add_observer(self._filter)
        self._filter()

    def _filter(self, *_):
        terms = self.query.value.strip().casefold().lstrip("/").split()
        matches = []
        for names, detail, row in self.index:
            if not all(term in detail for term in terms):
                continue
            rank = 0
            if terms and terms[0] not in names:
                rank = 1 if any(name.startswith(terms[0]) for name in names) else 2
            matches.append((rank, names[0], row))
        rows = [row for _, _, row in sorted(matches)]
        self.heading.set_text(
            f"COMMANDS   /   {len(rows)} of {len(self.index)}    ·    Type to filter"
        )
        self.hint.set_text(
            "↑↓ choose · Enter stage · Tab scroll help · Esc back"
            if self.can_stage
            else "Draft protected · ↑↓ choose · Tab scroll help · Esc back"
        )
        self.replace_rows(
            rows, "No matching commands." if self.index else "No command registry available."
        )

    def describe(self):
        row = self.selected
        if row:
            spec = self.specs[row.key]
            self.caption = "COMMAND HELP"
            self.cards = (
                ("COMMAND", row.title),
                ("FROM", spec.source),
                ("ALIASES", "  ".join("/" + a for a in spec.aliases) or "—"),
            )
        else:
            self.caption = "COMMAND HELP"
            self.cards = ()
        super().describe()

    def handle(self, key):
        if key == "Tab":
            target = self.query if self.tree.focused_widget is self.body else self.body
            self.tree.focus_manager.request_focus(target, "command-help")
            return True
        if self.tree.focused_widget is not self.query:
            return False
        if key in ("Up", "Down"):
            self.choices.move_cursor(1 if key == "Down" else -1)
        elif key in ("PageUp", "PageDown"):
            self.choices.move_cursor_page(1 if key == "PageDown" else -1)
        elif key == "Enter":
            self.choices.activate_cursor()
        else:
            return False
        return True

    def activate(self, index):
        if self.can_stage and self.selected and index == self.choices.cursor_key:
            asyncio.get_running_loop().call_soon(self.close, self, self.selected.key)
