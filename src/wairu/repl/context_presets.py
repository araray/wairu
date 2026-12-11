"""Save reusable workspace text selections in llmcore's context preset store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from wairu.repl.source_quotes import MAX_QUOTE_LINES, numbered_excerpt, render_quote, resolve_draft_path
from wairu.sessions.journal import CoordinatorBusy, JournalWriter, default_journal
from wairu.workspace_instructions import instruction_scope

_KIND = "wairu.workspace-files.v1"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_RANGE = re.compile(r"(.+)#L([0-9]{1,9})(?:-L([0-9]{1,9}))?")
_MAX_SOURCES = 12
_MAX_CONTEXT_BYTES = 24 * 1024
_USAGE = "Use /context preset list, save NAME PATH […], show NAME, use NAME [PROMPT], or delete NAME."


@dataclass(frozen=True)
class PresetDraft:
    name: str
    text: str


@dataclass(frozen=True)
class _Source:
    path: str
    first: int | None
    last: int | None

    def __post_init__(self):
        path = Path(self.path)
        if (path.is_absolute() or not path.parts or ".." in path.parts or not self.path.isprintable()
                or path.as_posix() != self.path):
            raise ValueError("A saved context path must be relative to this checkout")
        if self.first is None and self.last is None:
            return
        if not (type(self.first) is type(self.last) is int and 1 <= self.first <= self.last < 10**9
                and self.last - self.first < MAX_QUOTE_LINES):
            raise ValueError(f"Choose up to {MAX_QUOTE_LINES} consecutive lines with PATH#L1-L{MAX_QUOTE_LINES}")

    def description(self):
        path = json.dumps(self.path, ensure_ascii=False)
        return f"{path} · lines {self.first}–{self.last}" if self.first is not None else f"{path} · entire file"


def _select_sources(workspace, directory, allowed, raw):
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError('Quote paths with spaces, for example "notes v2.md#L4-L12".') from exc
    if not 1 <= len(tokens) <= _MAX_SOURCES:
        raise ValueError(f"Choose between 1 and {_MAX_SOURCES} files or excerpts")
    sources = []
    for token in tokens:
        match = _RANGE.fullmatch(token)
        path, first, last = match.groups() if match else (token, None, None)
        if not path or not path.isprintable():
            raise ValueError("Choose files with displayable paths")
        resolved, _ = resolve_draft_path(workspace, directory, allowed, Path(path))
        sources.append(_Source(
            resolved.relative_to(workspace).as_posix(), int(first) if first else None,
            int(last or first) if first else None,
        ))
    return _validate_selection(sources)


def _validate_selection(sources):
    if not 1 <= len(sources) <= _MAX_SOURCES:
        raise ValueError(f"Choose between 1 and {_MAX_SOURCES} files or excerpts")
    if len(sources) != len(set(sources)):
        raise ValueError("Choose each excerpt once")
    return sources


def _render_sources(workspace, directory, allowed, sources):
    quotes, size = [], 0
    for source in sources:
        selected = workspace / source.path
        path, relative = resolve_draft_path(workspace, directory, allowed, selected)
        if path != selected:
            raise ValueError(f"Saved context path changed its destination: {source.path}")
        try:
            quote = render_quote(*numbered_excerpt(path, relative, source.first, source.last))
        except (ValueError, OSError) as exc:
            raise ValueError(f"{source.path} · {exc}") from exc
        if any(not char.isprintable() and char not in "\n\t" for char in quote):
            raise ValueError(f"{source.path} · The selected lines contain terminal control characters")
        size += len(quote.encode("utf-8"))
        if size > _MAX_CONTEXT_BYTES:
            raise ValueError("The context selection exceeds 24 KiB. Choose shorter excerpts")
        quotes.append(quote)
    return "\n".join(quotes)


def _metadata(workspace, label):
    return {"kind": _KIND, "workspace": str(workspace), "label": label}


def _stored_sources(preset, name, workspace, label):
    from llmcore.models import ContextItemType

    if preset.name != name or preset.metadata != _metadata(workspace, label):
        raise ValueError("That context preset does not belong to this checkout")
    sources = []
    for item in preset.items:
        if (item.type != ContextItemType.PRESET_FILE_REFERENCE or item.content is not None
                or not isinstance(item.source_identifier, str) or set(item.metadata) != {"first", "last"}):
            raise ValueError("The saved context preset has an invalid file selection")
        sources.append(_Source(item.source_identifier, item.metadata["first"], item.metadata["last"]))
    return _validate_selection(sources)


async def _save_preset(client, preset):
    from llmcore.exceptions import LLMCoreError

    save = asyncio.create_task(client.save_context_preset(preset))
    try:
        await asyncio.shield(save)
    except asyncio.CancelledError:
        await asyncio.gather(save, return_exceptions=True)
        if save.cancelled() or save.exception() is not None:
            with suppress(LLMCoreError, OSError, NotImplementedError):
                await client.delete_context_preset(preset.name)
        raise
    except (LLMCoreError, OSError):
        with suppress(LLMCoreError, OSError, NotImplementedError):
            await client.delete_context_preset(preset.name)
        raise


async def context_preset_command(session, args: str) -> str | PresetDraft:
    from llmcore.exceptions import LLMCoreError
    from llmcore.models import ContextItemType, ContextPreset, ContextPresetItem

    fields = args.split(maxsplit=2)
    action = fields[0].casefold() if fields else "list"
    if (action == "list" and len(fields) > 1 or action in {"show", "delete"} and len(fields) != 2
            or action == "use" and len(fields) < 2 or action == "save" and len(fields) != 3
            or action not in {"list", "save", "show", "use", "delete"}):
        raise ValueError(_USAGE)
    label = fields[1].lower() if len(fields) > 1 else ""
    if label and not _NAME.fullmatch(label):
        raise ValueError("Use a preset name of up to 40 letters, numbers, hyphens or underscores")
    client = getattr(session, "_llmcore", None)
    if not all(callable(getattr(client, name, None)) for name in (
        "list_context_presets", "get_context_preset", "save_context_preset", "delete_context_preset",
    )):
        raise ValueError("Context presets require an initialized llmcore client with preset storage")

    directory = Path.cwd().resolve()
    workspace, _ = instruction_scope(directory)
    namespace = hashlib.sha256(os.fsencode(workspace)).hexdigest()
    prefix = f"wairu-context-{namespace}-"
    name = prefix + label
    allowed = ()
    if action in {"save", "use"}:
        allowed = tuple(directory / Path(root).expanduser() for root in session.draft_file_roots())
    if action == "save":
        sources = await asyncio.to_thread(_select_sources, workspace, directory, allowed, fields[2])
        await asyncio.to_thread(_render_sources, workspace, directory, allowed, sources)

    lock = JournalWriter(default_journal(), str(workspace), "", "context-presets", namespace[:32])
    try:
        with lock.claim(shared=action in {"list", "show", "use"}):
            if action == "list":
                rows = await client.list_context_presets()
                labels = sorted(
                    label for row in rows
                    if row["name"].startswith(prefix) and _NAME.fullmatch(label := row["name"][len(prefix):])
                    and row["metadata"] == _metadata(workspace, label)
                )
                return "\n".join(labels) if labels else "No saved context presets for this checkout"
            preset = await client.get_context_preset(name)
            if action == "save":
                if preset is not None:
                    raise ValueError("That context preset name is already in use")
                await _save_preset(client, ContextPreset(
                    name=name, metadata=_metadata(workspace, label), items=[
                        ContextPresetItem(
                            type=ContextItemType.PRESET_FILE_REFERENCE, source_identifier=item.path,
                            metadata={"first": item.first, "last": item.last},
                        )
                        for item in sources
                    ],
                ))
                return f"Saved context preset {label} · {len(sources)} excerpts"
            if preset is None:
                raise ValueError("No context preset with that name in this checkout")
            sources = _stored_sources(preset, name, workspace, label)
            if action == "delete":
                if not await client.delete_context_preset(name):
                    raise ValueError("The context preset could not be deleted")
                return f"Deleted context preset {label}"
    except CoordinatorBusy:
        raise ValueError("Another terminal is updating context presets. Try again.") from None
    except (LLMCoreError, NotImplementedError):
        raise ValueError("Could not access the llmcore context preset store") from None
    if action == "show":
        return "\n".join((f"Context preset {label}", *(item.description() for item in sources)))
    text = await asyncio.to_thread(_render_sources, workspace, directory, allowed, sources)
    prompt = f"\n{fields[2]}" if len(fields) == 3 else ""
    return PresetDraft(label, f"Workspace context preset {label}\n\n{text}{prompt}")
