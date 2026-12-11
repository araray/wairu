"""Exact post-images for an approved editor compare-and-apply operation."""

import json
import re

from wairu.plugins.text_edits import byte_revision

EDITOR_APPLY_VERSION = 1
EDITOR_APPLY_CAPABILITY = "wairu.dev/versionedEdit"
EDITOR_APPLY_METHOD = "wairu.dev/applyReviewedEdit"
EDITOR_EDIT_CONFLICT = "conflict"
_MAX_TEXT_WIRE_BYTES = 4 * 1024 * 1024
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")


def _bounded(texts):
    return len(json.dumps(texts, ensure_ascii=True).encode()) <= _MAX_TEXT_WIRE_BYTES


def prepare_editor_apply(texts):
    # Larger approved changes keep their interactive save-and-verify handoff.
    return {"version": EDITOR_APPLY_VERSION, "texts": texts} if _bounded(texts) else None


def valid_editor_apply(operation, files):
    if (not isinstance(operation, dict) or set(operation) != {"version", "texts"}
            or type(operation["version"]) is not int or operation["version"] != EDITOR_APPLY_VERSION):
        return False
    texts = operation["texts"]
    if not isinstance(texts, list) or len(texts) != len(files):
        return False
    try:
        for file, text in zip(files, texts, strict=True):
            before = file.get("before")
            if not isinstance(before, str) or (before != "absent" and not _REVISION.fullmatch(before)):
                return False
            if text is None:
                if file.get("after") != "absent":
                    return False
            elif not isinstance(text, str) or byte_revision(text.encode()) != file.get("after"):
                return False
    except UnicodeError:
        return False
    return _bounded(texts)
