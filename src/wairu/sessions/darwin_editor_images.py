"""Private, turn-scoped image snapshots for recorded Darwin terminals and ACP."""

import re
import sqlite3
from hashlib import sha256

from wairu.sessions.handoff_images import (
    ACP_IMAGE_BYTES,
    DRAFT_IMAGE_TYPES,
    MAX_BYTES,
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    decode_saved_image,
    draft_image_type,
    encode_draft_image,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


def prepare_recorded_images(images, *, terminal):
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"A prompt can include at most {MAX_IMAGES} images")
    manifest, blobs = [], []
    remaining = MAX_BYTES if terminal else ACP_IMAGE_BYTES
    for image in images:
        raw = decode_saved_image(image)
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError(f"Prompt images exceed {(MAX_BYTES if terminal else ACP_IMAGE_BYTES) // (1024 * 1024)} MiB")
        if draft_image_type(raw) != image["media_type"]:
            raise ValueError("The image bytes do not match the offered media type")
        manifest.append({"media_type": image["media_type"], "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
        blobs.append(raw)
    validate_recorded_images(manifest, terminal=terminal)
    return manifest, blobs


def validate_recorded_images(manifest, *, terminal):
    if not isinstance(manifest, list) or not 1 <= len(manifest) <= MAX_IMAGES:
        raise ValueError("Invalid recorded Darwin image manifest.")
    image_limit = MAX_IMAGE_BYTES if terminal else ACP_IMAGE_BYTES
    total = 0
    for image in manifest:
        if (not isinstance(image, dict) or image.keys() != {"media_type", "bytes", "sha256"}
                or image["media_type"] not in DRAFT_IMAGE_TYPES or type(image["bytes"]) is not int
                or not 0 < image["bytes"] <= image_limit
                or not isinstance(image["sha256"], str) or not _SHA256.fullmatch(image["sha256"])):
            raise ValueError("Invalid recorded Darwin image.")
        total += image["bytes"]
    if total > (MAX_BYTES if terminal else ACP_IMAGE_BYTES):
        raise ValueError("Recorded Darwin images exceed the prompt image limit.")


def insert_recorded_images(db, turn_id, blobs):
    # Retain the original table name for existing ACP recordings.
    db.execute("""CREATE TABLE IF NOT EXISTS darwin_editor_images (
        stream TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        data BLOB NOT NULL,
        PRIMARY KEY(stream, ordinal)
    )""")
    db.executemany("INSERT INTO darwin_editor_images VALUES (?, ?, ?)",
                   ((turn_id, position, blob) for position, blob in enumerate(blobs)))


def restore_recorded_images(recording):
    if "terminal_images" not in recording.opening and "editor_images" not in recording.opening:
        return ()
    writer = recording.writer
    try:
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            return restore_recorded_images_in(db, recording)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("The saved Darwin image bytes are unavailable.") from exc


def restore_recorded_images_in(db, recording, *, ordinal=None, byte_limit=None):
    terminal = "terminal_images" in recording.opening
    manifest = recording.opening.get("terminal_images" if terminal else "editor_images")
    if manifest is None:
        return ()
    validate_recorded_images(manifest, terminal=terminal)
    if ordinal is not None and not 0 <= ordinal < len(manifest):
        raise ValueError("Choose one of the saved image positions")
    selected = manifest if ordinal is None else [manifest[ordinal]]
    if byte_limit is not None and sum(item["bytes"] for item in selected) > byte_limit:
        raise ValueError("Saved Darwin images exceed the private archive size limit")
    stream = recording.writer.id
    rows = db.execute(
        "SELECT ordinal, length(data), typeof(data) FROM darwin_editor_images "
        "WHERE stream=? ORDER BY ordinal LIMIT ?", (stream, MAX_IMAGES + 1),
    ).fetchall()
    if [tuple(row) for row in rows] != [(position, item["bytes"], "blob") for position, item in enumerate(manifest)]:
        raise ValueError("The saved Darwin image bytes are unavailable or changed.")
    blobs = [row[0] for row in db.execute(
        "SELECT data FROM darwin_editor_images WHERE stream=? AND (? IS NULL OR ordinal=?) ORDER BY ordinal",
        (stream, ordinal, ordinal),
    )]
    images = []
    for item, raw in zip(selected, blobs, strict=True):
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("The saved Darwin image bytes changed.")
        images.append(encode_draft_image(raw, expected_type=item["media_type"]))
    return images
