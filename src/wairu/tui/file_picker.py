"""Browse scoped paths and stage revision-bearing excerpts in an AVUI draft."""

import asyncio
import heapq
import json
import os
import re
import shlex
from collections import Counter
from pathlib import Path
from threading import Event

from avui.layout import Length
from avui.text import ControlPolicy, SanitizeOptions, graphemes, sanitize
from avui.widget import WidgetConfig
from avui.widgets import Label, ListSelectionMode, ListView, Stack, TextInput

from wairu.plugins.lexical_search import (
    SearchBudget,
    SearchPageError,
    SearchSkip,
    discover_files,
    inherited_ignore_rules,
    snapshot_text,
)
from wairu.plugins.text_edits import byte_revision
from wairu.repl.source_quotes import MAX_QUOTE_LINES, numbered_excerpt, render_quote, resolve_draft_path
from wairu.sessions.code_search_receipt import (
    MAX_SEARCH_SOURCE_BYTES,
    search_hit_locator,
    search_source_excerpt,
)
from wairu.sessions.document_snapshot import MAX_DOCUMENT_BYTES, document_snapshot
from wairu.sessions.handoff_images import (
    MAX_BYTES,
    MAX_IMAGES,
    read_draft_image,
    validate_draft_images,
)
from wairu.tui.clipboard import MAX_PASTED_FILES

_MENTION = re.compile(r"""(?<!\S)@(?:"([^"]*)|([^\s@"']*))$""")
_RESULTS = 32
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})


def mention_at_cursor(composer):
    if composer.has_selection or composer.submission_pending or composer.value.lstrip().startswith("/"):
        return None
    cursor = composer.cursor
    number = composer.buffer.find_line(cursor.line_id)
    if number is None:
        return None
    line = graphemes(composer.buffer.plain_line(number))
    if cursor.grapheme < len(line) and not line[cursor.grapheme].isspace():
        return None
    before = "".join(line[:cursor.grapheme])
    match = _MENTION.search(before)
    if match is None:
        return None
    prefix = match[1] if match[1] is not None else match[2]
    return prefix, len(graphemes(before[:match.start()])), cursor.grapheme == len(line)


def format_mention(path):
    if any(char.isspace() or char in "@\"'\\" for char in path):
        path = json.dumps(path, ensure_ascii=False)
    return f"@{path}"


def file_reference_text(composer, paths):
    """Add separators at the current selection without rewriting its neighbors."""
    start, end = composer.selection
    start_line = composer.buffer.find_line(start.line_id)
    end_line = composer.buffer.find_line(end.line_id)
    before = graphemes(composer.buffer.plain_line(start_line))
    after = graphemes(composer.buffer.plain_line(end_line))
    prefix = " " if start.grapheme and not before[start.grapheme - 1].isspace() else ""
    suffix = " " if end.grapheme >= len(after) or not after[end.grapheme].isspace() else ""
    return prefix + " ".join(format_mention(path) for path in paths) + suffix


class DraftFiles:
    def __init__(self, workspace, allowed_dirs, *, directory=None):
        self.workspace = workspace
        self.directory = directory or workspace
        try:
            self.allowed_dirs = tuple(self.directory / Path(root).expanduser() for root in allowed_dirs)
        except RuntimeError as exc:
            raise ValueError("Could not expand a configured file root") from exc

    def _resolve(self, path):
        return resolve_draft_path(self.workspace, self.directory, self.allowed_dirs, path)

    def prepare_attachments(self, paths, staged, *, image_only=False):
        """Prepare one ordered file selection while leaving both drafts untouched."""
        if not 1 <= len(paths) <= MAX_PASTED_FILES:
            raise ValueError(f"Choose between 1 and {MAX_PASTED_FILES} files")
        references, images = [], []
        size = validate_draft_images(staged)
        for path in paths:
            if not str(path).isprintable():
                raise ValueError("Choose files with displayable paths")
            try:
                candidate = self.directory / path.expanduser()
            except RuntimeError as exc:
                raise ValueError("Could not resolve the selected file path") from exc
            if (path.suffix.casefold() in _IMAGE_SUFFIXES or image_only) and candidate.is_file():
                if len(staged) + len(images) == MAX_IMAGES:
                    raise ValueError(f"A prompt holds at most {MAX_IMAGES} images")
                image = read_draft_image(candidate)
                size += validate_draft_images((image,))
                if size > MAX_BYTES:
                    raise ValueError("The draft images exceed 64 MiB in total")
                images.append(image)
            elif image_only:
                raise ValueError("Select regular image files for /image paste")
            else:
                resolved, relative = self._resolve(path)
                if resolved.is_dir():
                    relative += "/"
                elif not resolved.is_file():
                    raise ValueError("Choose existing workspace files or directories")
                references.append(relative)
        return references, images

    def suggestions(self, query, budget):
        scope = self.workspace
        try:
            allowed = [path.resolve() for path in self.allowed_dirs]
        except RuntimeError as exc:
            raise ValueError("Could not resolve a configured file root") from exc
        roots = {scope} if not allowed else {
            scope if scope.is_relative_to(root) else root
            for root in allowed if root.is_relative_to(scope) or scope.is_relative_to(root)
        }
        roots = sorted(root for root in roots if not any(parent in roots for parent in root.parents))
        query = query.removeprefix("./")
        folder, slash, _ = query.rpartition("/")
        if slash and folder and not folder.startswith("/"):
            anchor = Path(os.path.abspath(self.directory / folder))
            if anchor.is_relative_to(scope):
                scoped = [anchor if anchor.is_relative_to(root) else root for root in roots
                          if anchor.is_relative_to(root) or root.is_relative_to(anchor)]
                if scoped and anchor.is_dir() and anchor.resolve() == anchor:
                    roots = scoped
        query = query.casefold()
        limited = False

        def matches():
            nonlocal limited
            try:
                for root in roots:
                    rules = inherited_ignore_rules(scope, root, directory=True, budget=budget)
                    if rules is None:
                        continue
                    for path in discover_files(root, Path("*"), recursive=True, budget=budget,
                                               skipped=Counter(), rules=rules):
                        filename = os.path.relpath(path, self.directory)
                        if filename.isprintable() and query in filename.casefold():
                            yield filename
            except SearchPageError as exc:
                if exc.code != "search_timeout":
                    raise
                limited = True

        rows = heapq.nsmallest(_RESULTS + 1, matches(), key=lambda path: (
            path.casefold() != query, path.casefold().find(query), path.count("/"), path.casefold(), path,
        ))
        return rows[:_RESULTS], limited or len(rows) > _RESULTS

    def quote(self, args):
        try:
            parts = shlex.split(args)
        except ValueError as exc:
            raise ValueError("Quote paths with spaces, for example /quote \"notes v2.md\" 4 12") from exc
        if len(parts) not in (2, 3) or any(not re.fullmatch(r"[0-9]{1,9}", value) for value in parts[1:]):
            raise ValueError("Use /quote PATH FIRST [LAST]")
        first, last = int(parts[1]), int(parts[-1])
        if not 0 < first <= last or last - first >= MAX_QUOTE_LINES:
            raise ValueError(f"Choose up to {MAX_QUOTE_LINES} consecutive lines, numbered from 1")
        path, relative = self._resolve(Path(parts[0]))
        return self._render_quote(*numbered_excerpt(path, relative, first, last))

    def quote_search_hit(self, hit):
        """Stage the observed excerpt after rechecking the exact file revision."""
        relative, revision, span, excerpt = self.verify_search_hit(hit)
        label = json.dumps(relative, ensure_ascii=False)
        locator = f"{label} lines {span['start_line']}-{span['end_line']}"
        if span["start_column"] or hit.get("excerpt_truncated"):
            locator += f" from column {span['start_column']} to column {span['end_column']} exclusive"
        label = f"Search excerpt from {locator} ({revision})"
        if receipt := hit.get("receipt_sha256"):
            label += f" · receipt {receipt} · hit #{hit['receipt_rank']}"
        return self._render_quote(label, excerpt)

    def search_editor_target(self, hit):
        _, _, span, _ = self.verify_search_hit(hit)
        return self.workspace / hit["file_path"], span["start_line"]

    def verify_search_hit(self, hit):
        if hit.get("status") != "current" or hit.get("source_kind") != "working_tree":
            raise ValueError(hit.get("source_problem") or "Choose a verified working-tree match")
        relative, data = self._search_snapshot(hit["file_path"])
        revision = byte_revision(data)
        if revision != hit["file_revision"]:
            raise ValueError("Source changed since the search. Run /search again.")
        span = hit.get("locator") or search_hit_locator(hit, indexed="chunk_id" in hit)
        excerpt = search_source_excerpt(data, span)
        if excerpt != hit["content"] or byte_revision(excerpt.encode("utf-8")) != hit["excerpt_revision"]:
            raise ValueError("The recorded excerpt does not match its source span. Run /search again.")
        for path, expected in {(edge["imported"], edge["imported_revision"]) for edge in hit.get("relationships", ())}:
            _, target = self._search_snapshot(path)
            if byte_revision(target) != expected:
                raise ValueError("Imported source changed since the search. Run /search again.")
        if any("resolution" in edge for edge in hit.get("relationships", ())):
            from wairu.plugins.code_dependencies import dependency_resolution_is_current

            roots = [root.resolve() for root in self.allowed_dirs] or [self.workspace]
            for edge in hit["relationships"]:
                if "resolution" in edge and (edge["importer"] != hit["file_path"]
                        or not dependency_resolution_is_current(self.workspace, edge, roots)):
                    kind = "Include" if edge["kind"] == "includes" else "Import"
                    raise ValueError(f"{kind} resolution changed since the search. Run /search again.")
        return relative, revision, span, excerpt

    def quote_navigation(self, entry):
        """Read source lines using the language server's coordinate and revision rules."""
        _, relative, snapshot = self._verified_navigation(entry)
        first, last = entry.first, min(entry.first + 19, entry.last)
        excerpt = "\n".join(f"{number}|{snapshot.lines[number - 1]}" for number in range(first, last + 1))
        filename = json.dumps(relative, ensure_ascii=False)
        label = f"Language navigation excerpt from {filename} lines {first}-{last} ({snapshot.revision})"
        return self._render_quote(label, excerpt)

    def navigation_editor_target(self, entry):
        path, _, _ = self._verified_navigation(entry)
        return path, entry.first

    def _verified_navigation(self, entry):
        source = Path(entry.path)
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Choose a workspace navigation result")
        candidate = self.directory / source
        path, relative = self._resolve(candidate)
        if path != candidate:
            raise ValueError("The source path changed. Run /lsp again.")
        try:
            snapshot = document_snapshot(snapshot_text(path, MAX_DOCUMENT_BYTES, Event()), "disk")
        except SearchSkip as exc:
            raise ValueError("The source is unavailable. Run /lsp again.") from exc
        if snapshot.revision != entry.revision:
            raise ValueError("The source changed. Run /lsp again.")
        first, last = entry.first, min(entry.first + 19, entry.last)
        if not 0 < first <= last <= len(snapshot.lines):
            raise ValueError("The result no longer addresses these source lines.")
        return path, relative, snapshot

    def _search_snapshot(self, filename):
        source = Path(filename)
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Choose a workspace source")
        candidate = self.workspace / source
        path, relative = self._resolve(candidate)
        if path != candidate:
            raise ValueError("Source path changed since the search. Run /search again.")
        try:
            data = snapshot_text(path, MAX_SEARCH_SOURCE_BYTES, Event())
        except (SearchSkip, FileNotFoundError) as exc:
            raise ValueError("Source unavailable for quoting. Run /search again.") from exc
        return relative, data

    @staticmethod
    def _render_quote(label, excerpt):
        quote = render_quote(label, excerpt)
        if sanitize(quote, SanitizeOptions(control=ControlPolicy.DROP, preserve_tabs=True)) != quote:
            raise ValueError("The selected lines contain terminal control characters")
        return quote


class FilePicker(Stack):
    def __init__(self, source, prefix, close):
        self.source, self.close = source, close
        self.budget = self.task = self.router = self.key_handler = None
        self.rows = ()
        self.query = TextInput(WidgetConfig("workspace-path-filter", tab_index=1))
        self.query.set_placeholder("Filter workspace paths")
        self.query.set_max_length(4096)
        self.query.set_value(prefix)
        self.query.move_end()
        self.query.value_property.add_observer(self._query_changed)
        self.list = ListView(WidgetConfig("workspace-paths", tab_index=2))
        self.list.set_selection_mode(ListSelectionMode.NONE)
        self.hint = Label("Searching… · Esc back")
        super().__init__(Label("Workspace files"), self.query, self.list, self.hint, id="file-picker")
        self.set_tracks([Length.cells(1), Length.cells(1), Length.fill(), Length.cells(1)])

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)
        self.task = asyncio.create_task(self._search(self.query.value))

    def on_unmount(self):
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
            self.key_handler = None
        self._stop_search()
        super().on_unmount()

    def _stop_search(self):
        if self.budget is not None:
            self.budget.stop.set()
            self.budget = None
        if self.task is not None:
            self.task.cancel()
            self.task = None

    def _query_changed(self, _previous, query):
        self._stop_search()
        self.rows = ()
        self.list.model.replace_all([])
        self.hint.set_text("Searching… · Esc back")
        self.task = asyncio.create_task(self._search(query, delay=0.08))

    async def _search(self, query, *, delay=0):
        if delay:
            await asyncio.sleep(delay)
        self.budget = SearchBudget(1)
        try:
            rows, limited = await asyncio.to_thread(self.source.suggestions, query, self.budget)
        except (OSError, ValueError) as exc:
            self.hint.set_text(f"Could not list files. {exc} · Esc back")
            return
        self.rows = tuple(rows)
        self.list.model.replace_all([{"id": str(index), "label": path} for index, path in enumerate(rows)])
        if rows:
            self.list.move_cursor_edge(False)
        if limited and rows:
            self.hint.set_text("Partial results · Type to refine · Enter inserts · Esc back")
        elif rows:
            self.hint.set_text("Enter inserts path · Esc back")
        elif limited:
            self.hint.set_text("Search timed out · Type a narrower path · Esc back")
        else:
            self.hint.set_text("No matching files · Esc back")

    def _key(self, context):
        key = context.event.payload.get("key")
        if key in ("Esc", "Escape", "Enter"):
            if key != "Enter" or (self.rows and self.list.cursor_key is not None):
                path = self.rows[int(self.list.cursor_key)] if key == "Enter" else None
                asyncio.get_running_loop().call_soon(self.close, self, path)
        elif self.tree.focused_widget is self.query and key in {"Up", "Down"}:
            self.list.move_cursor(-1 if key == "Up" else 1)
        elif self.tree.focused_widget is self.query and key in {"PageUp", "PageDown"}:
            self.list.move_cursor_page(-1 if key == "PageUp" else 1)
        else:
            return
        context.mark_handled()
        context.prevent_default()
        context.stop_propagation()
