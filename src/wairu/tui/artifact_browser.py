"""Browse bounded catalog and byte ranges from settled artifacts."""

import asyncio
import sqlite3

from avui import Application
from avui.backend import ColorLevel
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    CanvasRendererMetadata,
    CanvasWidget,
    Label,
    Stack,
    TextBuffer,
    TextBufferConfig,
    TextView,
    TextWrap,
)

from wairu.host.artifact_access import format_artifact_page, visible_artifact_text
from wairu.repl.artifact_commands import catalog_label
from wairu.tui.artifact_images import (
    IMAGE_FORMATS,
    IMAGE_PREVIEW_BYTES,
    decode_artifact_image,
    paint_artifact_image,
)
from wairu.tui.trace_browser import TraceEntryList


def _label(record):
    return visible_artifact_text(record.get("label") or f"Step {record.get('step', '?')} · {record.get('stream', 'output')}")


class ArtifactBrowser(Stack):
    def __init__(self, access, first, close):
        self.access = access
        self.close = close
        self.catalog = first
        self.catalog_starts = [first["after"]]
        self.selected = None
        self.offsets = []
        self.next_offset = None
        self.lookup = None
        self.router = self.key_handler = None
        self.title = Label("Retained artifacts")
        self.selection = TraceEntryList(self.activate)
        self.status = Label("↑↓ Select · Enter Open · Esc Close")
        self.detail = TextView(
            WidgetConfig("artifact-content", focusable=True, tab_index=2),
            TextBuffer(TextBufferConfig(max_lines=8192, max_line_bytes=16 * 1024)),
        )
        self.detail.set_selectable(True)
        self.detail.set_wrap(TextWrap.CHAR)
        self.image = CanvasWidget(WidgetConfig("artifact-image"))
        self.body = Stack(self.detail, self.image)
        super().__init__(self.title, self.selection, self.status, self.body, id="artifact-browser")
        self._catalog_view()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.lookup is not None:
            self.lookup.cancel()
        if self.key_handler is not None:
            self.router.remove_handler(self.key_handler)
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close()
            context.mark_handled()

    def _rows(self, rows):
        rows.append({"id": "close", "label": "Close artifacts"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.set_tracks([Length.cells(1), Length.cells(min(6, len(rows))), Length.cells(1), Length.fill()])

    def _text(self, text):
        self.image.set_paint_callback(None)
        self.image.set_visibility(Visibility.HIDDEN)
        self.detail.set_visibility(Visibility.VISIBLE)
        self.body.set_tracks([Length.fill(), Length.cells(0)])
        self.detail.set_text(text)
        self.detail.scroll_to_line(0)

    def _image(self, thumbnail):
        def draw(painter, context):
            tree = self.image.tree
            profile = tree.style_engine.capabilities if tree is not None and tree.style_engine is not None else None
            color = (profile is not None and profile.unicode.utf8 and not profile.color.no_color
                     and profile.color.level is not ColorLevel.MONO)
            paint_artifact_image(painter, context, thumbnail, color=color)

        self.image.set_paint_callback(draw, metadata=CanvasRendererMetadata(
            accessible_name="Retained artifact image",
            accessible_value=f"{thumbnail.width} by {thumbnail.height} pixels",
        ))
        self.detail.set_visibility(Visibility.HIDDEN)
        self.image.set_visibility(Visibility.VISIBLE)
        self.body.set_tracks([Length.cells(0), Length.fill()])

    def _catalog_view(self):
        self.selected = None
        self.title.set_text(f"Retained artifacts · journal #{self.catalog['through_seq']}")
        self.status.set_text("↑↓ Select · Enter Open · Esc Close")
        rows = [
            {"id": item["artifact_id"], "label": f"{_label(item)} · {item['state']} · {item['retained_bytes']} bytes"}
            for item in self.catalog["artifacts"]
        ]
        if len(self.catalog_starts) > 1:
            rows.append({"id": "earlier", "label": "Previous artifacts"})
        if self.catalog["next_after"] is not None:
            rows.append({"id": "later", "label": "Next artifacts"})
        self._rows(rows)
        self._text("Select an artifact to verify its retained bytes." if self.catalog["artifacts"] else
                   "This journal prefix contains no settled artifacts.")

    def activate(self, key):
        if key == "close":
            self.close()
        elif self.lookup is None:
            if key == "catalog":
                self._catalog_view()
            elif key == "earlier":
                self.lookup = asyncio.create_task(self._load_catalog(self.catalog_starts[:-1]))
            elif key == "later":
                self.lookup = asyncio.create_task(
                    self._load_catalog([*self.catalog_starts, self.catalog["next_after"]]),
                )
            elif key in ("previous-page", "next-page"):
                offsets = self.offsets[:-1] if key == "previous-page" else [*self.offsets, self.next_offset]
                self.lookup = asyncio.create_task(self._load_bytes(self.selected, offsets))
            elif key == "preview-image":
                self.lookup = asyncio.create_task(self._load_image(self.selected))
            elif key == "view-bytes":
                self.lookup = asyncio.create_task(self._load_bytes(self.selected, [0]))
            else:
                record = next(item for item in self.catalog["artifacts"] if item["artifact_id"] == key)
                operation = self._load_image(record) if record.get("media_type") in IMAGE_FORMATS else self._load_bytes(record, [0])
                self.lookup = asyncio.create_task(operation)

    async def _load_catalog(self, starts):
        try:
            self.catalog = await self.access.catalog(after=starts[-1], through=self.catalog["through_seq"])
            self.catalog_starts = starts
            self._catalog_view()
        except (OSError, ValueError) as exc:
            self._text(str(exc))
        finally:
            self.lookup = None

    async def _load_image(self, record):
        self.selected, self.offsets, self.next_offset = record, [], None
        self._rows([
            {"id": "view-bytes", "label": "View verified bytes"},
            {"id": "catalog", "label": "Return to artifact list"},
        ])
        self.title.set_text(f"{_label(record)} · image preview")
        self.status.set_text("Verifying retained image…")
        self._text("")
        try:
            if record["retained_bytes"] > IMAGE_PREVIEW_BYTES:
                raise ValueError("Image preview supports retained images up to 20 MiB")
            metadata, data = await self.access.read_full(
                record["artifact_id"], expected=record["sha256"], max_bytes=IMAGE_PREVIEW_BYTES,
            )
            media_type = record["media_type"]
            if metadata.get("media_type") != media_type:
                raise ValueError("The retained media type differs from the reviewed catalog row")
            thumbnail = await asyncio.to_thread(decode_artifact_image, data, media_type)
        except (OSError, ValueError) as exc:
            self._text(visible_artifact_text(str(exc)))
        else:
            self.title.set_text(f"{_label(metadata)} · {thumbnail.width}x{thumbnail.height} · verified image")
            self._image(thumbnail)
        finally:
            self.status.set_text("↑↓ Select · Enter Open · Esc Close")
            self.lookup = None

    async def _load_bytes(self, record, offsets):
        try:
            self.status.set_text("Verifying retained bytes…")
            page, data = await self.access.open(record["artifact_id"], offset=offsets[-1], expected=record["sha256"])
            metadata = page["artifact"]
            text, display_end = format_artifact_page(metadata, data, page["start"], page["end"])
        except (OSError, ValueError) as exc:
            self._text(str(exc))
        else:
            self.selected, self.offsets = record, offsets
            self.next_offset = None if display_end == metadata["retained_bytes"] else display_end
            rows = []
            if self.next_offset is not None:
                rows.append({"id": "next-page", "label": "Next bytes"})
            if len(offsets) > 1:
                rows.append({"id": "previous-page", "label": "Previous bytes"})
            if metadata.get("media_type") in IMAGE_FORMATS:
                rows.append({"id": "preview-image", "label": "Preview image"})
            rows.append({"id": "catalog", "label": "Return to artifact list"})
            self._rows(rows)
            self.title.set_text(f"{_label(metadata)} · verified bytes [{page['start']}, {display_end})")
            provenance = (
                f"\nSource {visible_artifact_text(metadata['source'])}" if "source" in metadata
                else f"\n{metadata['observed_bytes']} bytes observed" if metadata.get("gap") else ""
            )
            self._text(
                f"Artifact {metadata['artifact_id']} · {metadata['retained_bytes']} retained bytes{provenance}\n"
                f"SHA-256 {metadata['sha256']}\n\n{text or '(empty artifact)'}"
            )
        finally:
            self.status.set_text("↑↓ Select · Enter Open · Tab Scroll text · Esc Close")
            self.lookup = None


class ArtifactLibrary(Stack):
    def __init__(self, first, before, read_page, open_catalog, close):
        self.page = first
        self.starts = [before]
        self.read_page = read_page
        self.open_catalog = open_catalog
        self.close = close
        self.lookup = None
        self.selection = TraceEntryList(self.activate, identifier="artifact-catalogs")
        self.hint = Label("")
        super().__init__(Label("Retained workspace artifacts"), self.selection, self.hint, id="artifact-library")
        self.set_tracks([Length.cells(1), Length.fill(), Length.cells(1)])
        self._show_page()

    def on_mount(self):
        super().on_mount()
        self.router = self.tree.router
        self.key_handler = self.router.add_handler(self, "input.key.pressed", self._key, capture=True)

    def on_unmount(self):
        if self.lookup is not None:
            self.lookup.cancel()
        self.router.remove_handler(self.key_handler)
        super().on_unmount()

    def _key(self, context):
        payload = context.event.payload
        if isinstance(payload, dict) and payload.get("key") == "Esc":
            self.close(self)
            context.mark_handled()

    def _show_page(self):
        rows = [{"id": row["catalog_id"], "label": catalog_label(row)} for row in self.page["catalogs"]]
        if self.page["next_before"] is not None:
            rows.append({"id": "older", "label": "Older catalogs"})
        if len(self.starts) > 1:
            rows.append({"id": "newer", "label": "Newer catalogs"})
        rows.append({"id": "close", "label": "Return to chat"})
        self.selection.model.replace_all(rows)
        self.selection.move_cursor_edge(False)
        self.hint.set_text("↑↓ Select · Enter Open · Esc Chat" if self.page["catalogs"] else
                           "No saved catalogs on this page · Esc Chat")

    def activate(self, key):
        if key == "close":
            self.close(self)
        elif self.lookup is None:
            self.lookup = asyncio.create_task(self._select(key))

    async def _select(self, key):
        try:
            if key in ("older", "newer"):
                starts = [*self.starts, self.page["next_before"]] if key == "older" else self.starts[:-1]
                self.page = await self.read_page(starts[-1])
                self.starts = starts
                self._show_page()
            else:
                row = next(row for row in self.page["catalogs"] if row["catalog_id"] == key)
                await self.open_catalog(self, row)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(visible_artifact_text(str(exc)))
        finally:
            self.lookup = None


async def browse_artifacts(access, *, after=0, through=None):
    first = await access.catalog(after=after, through=through)
    app = Application(id="wairu-artifacts", title="Wairu artifacts")
    app.set_root(ArtifactBrowser(access, first, lambda: app.stop(reason="artifact preview closed")))
    await app.run_until_stopped()
