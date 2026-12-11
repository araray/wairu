"""Private, turn-scoped image snapshots for recorded Darwin ACP."""

import re
import sqlite3
from hashlib import sha256

from wairu.sessions.handoff_images import (
    ACP_IMAGE_BYTES,
    DRAFT_IMAGE_TYPES,
    MAX_IMAGES,
    decode_saved_image,
    draft_image_type,
    encode_draft_image,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


def prepare_editor_images(images):
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"An ACP prompt can include at most {MAX_IMAGES} images")
    manifest, blobs = [], []
    remaining = ACP_IMAGE_BYTES
    for image in images:
        raw = decode_saved_image(image)
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError("ACP prompt images exceed 10 MiB in total")
        if draft_image_type(raw) != image["media_type"]:
            raise ValueError("The image bytes do not match the offered media type")
        manifest.append({"media_type": image["media_type"], "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
        blobs.append(raw)
    validate_editor_images(manifest)
    return manifest, blobs


def validate_editor_images(manifest):
    if not isinstance(manifest, list) or not 1 <= len(manifest) <= MAX_IMAGES:
        raise ValueError("Invalid recorded Darwin editor image manifest.")
    total = 0
    for image in manifest:
        if (not isinstance(image, dict) or image.keys() != {"media_type", "bytes", "sha256"}
                or image["media_type"] not in DRAFT_IMAGE_TYPES or type(image["bytes"]) is not int
                or not 0 < image["bytes"] <= ACP_IMAGE_BYTES
                or not isinstance(image["sha256"], str) or not _SHA256.fullmatch(image["sha256"])):
            raise ValueError("Invalid recorded Darwin editor image.")
        total += image["bytes"]
    if total > ACP_IMAGE_BYTES:
        raise ValueError("Recorded Darwin editor images exceed the ACP image limit.")


def insert_editor_images(db, turn_id, blobs):
    db.execute("""CREATE TABLE IF NOT EXISTS darwin_editor_images (
        stream TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        data BLOB NOT NULL,
        PRIMARY KEY(stream, ordinal)
    )""")
    db.executemany("INSERT INTO darwin_editor_images VALUES (?, ?, ?)",
                   ((turn_id, position, blob) for position, blob in enumerate(blobs)))


def restore_editor_images(recording):
    manifest = recording.opening.get("editor_images")
    if manifest is None:
        return ()
    validate_editor_images(manifest)
    writer = recording.writer
    try:
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            rows = db.execute(
                "SELECT ordinal, length(data), typeof(data) FROM darwin_editor_images "
                "WHERE stream=? ORDER BY ordinal LIMIT ?", (writer.id, MAX_IMAGES + 1),
            ).fetchall()
            if [tuple(row) for row in rows] != [
                (position, item["bytes"], "blob") for position, item in enumerate(manifest)
            ]:
                raise ValueError("The saved Darwin editor image bytes are unavailable or changed.")
            blobs = [row[0] for row in db.execute(
                "SELECT data FROM darwin_editor_images WHERE stream=? ORDER BY ordinal", (writer.id,),
            )]
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("The saved Darwin editor image bytes are unavailable.") from exc
    images = []
    for item, raw in zip(manifest, blobs, strict=True):
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("The saved Darwin editor image bytes changed.")
        images.append(encode_draft_image(raw, expected_type=item["media_type"]))
    return images
