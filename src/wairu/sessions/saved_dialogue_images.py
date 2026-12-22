"""Recall the exact images on settled local and imported Darwin exchanges."""

import sqlite3

from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.darwin_editor_images import restore_recorded_images_in
from wairu.sessions.handoff_images import decode_saved_image, encode_draft_image


def saved_dialogue_image_report(journal, workspace, parent, limit_text=""):
    if limit_text and (not limit_text.isascii() or not limit_text.isdecimal() or len(limit_text) > 2):
        raise ValueError("Use /image-ref list [LIMIT] with a limit from 1 to 50")
    limit = int(limit_text) if limit_text else 5
    if not 1 <= limit <= 50:
        raise ValueError("Use /image-ref list [LIMIT] with a limit from 1 to 50")
    rows = read_dialogue(journal, workspace, parent, limit=limit, include_forks=True, images_only=True)
    lines = [f"/image-ref {row['turn_id']}/{index}"
             for row in rows for index in range(1, row["image_count"] + 1)]
    return "\n".join(("Saved dialogue images", *lines)) if lines else "No saved dialogue images in this conversation."


def saved_dialogue_image(journal, workspace, parent, reference):
    turn, separator, index = reference.rpartition("/")
    if (not separator or not turn or not index.isascii() or not index.isdecimal()
            or not 1 <= len(index) <= 2 or int(index) < 1):
        raise ValueError("Use a saved image reference from /image-ref list")
    rows = read_dialogue(journal, workspace, parent, limit=1, only_turn=turn, include_forks=True, images_only=True)
    if not rows or int(index) > rows[0]["image_count"]:
        raise ValueError("This saved image is unavailable in the current conversation")
    return load_dialogue_images(journal, workspace, rows, ordinal=int(index) - 1)[turn][0]


def _archived_images(db, workspace, turn, receipts):
    from wairu.sessions.portable import read_portable_import_in

    _, parent, ordinal = turn.split(":")
    if parent not in receipts:
        receipts[parent] = read_portable_import_in(db, workspace, parent)
    dialogue = (receipts[parent] or {}).get("dialogue", ())
    position = int(ordinal) - 1
    return dialogue[position].get("images", ()) if 0 <= position < len(dialogue) else ()


def _decoded_size(image):
    data = image["data"]
    return len(data) * 3 // 4 - (2 if data.endswith("==") else int(data.endswith("=")))


def load_dialogue_images(journal, workspace, exchanges, *, ordinal=None, byte_limit=None):
    """Read bytes for verified exchanges selected by the workspace dialogue reader."""
    from wairu.sessions.darwin_recording import load_darwin_turn_in

    result, receipts = {}, {}
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            for row in exchanges:
                count = row["image_count"]
                if not count:
                    continue
                turn = row["turn_id"]
                if row.get("imported"):
                    images = _archived_images(db, workspace, turn, receipts)
                    if len(images) != count:
                        raise ValueError("The archived dialogue image set changed")
                    images = images if ordinal is None else [images[ordinal]]
                    images = [encode_draft_image(decode_saved_image(image), expected_type=image["media_type"])
                              for image in images]
                else:
                    recording = load_darwin_turn_in(db, journal, workspace, turn)
                    if not recording or not recording.completed or recording.writer.tail != row["sequence"]:
                        raise ValueError("The recorded image turn changed")
                    images = restore_recorded_images_in(db, recording, ordinal=ordinal, byte_limit=byte_limit)
                    if len(images) != (count if ordinal is None else 1):
                        raise ValueError("The recorded dialogue image set changed")
                if byte_limit is not None:
                    byte_limit -= sum(_decoded_size(image) for image in images)
                    if byte_limit < 0:
                        raise ValueError("Saved Darwin images exceed the private archive size limit")
                result[turn] = images
    except (FileNotFoundError, sqlite3.Error) as exc:
        raise ValueError("The saved dialogue image bytes are unavailable") from exc
    return result
