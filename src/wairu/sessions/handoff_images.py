"""Identify exact inline images in the original private conversation."""

import re
from base64 import b64decode, b64encode
from binascii import Error
from hashlib import sha256
from os import fstat
from pathlib import Path
from stat import S_ISREG

from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest

IMAGE_TOKEN_ESTIMATE = 16_384
MAX_IMAGES = 8
MAX_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
ACP_IMAGE_BYTES = 10 * 1024 * 1024
DRAFT_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
_TYPE = re.compile(r"image/[a-zA-Z0-9][a-zA-Z0-9.+-]{0,63}")
_REFERENCE = re.compile(r"[0-9a-f]{64}")


class VisionRouteUnavailable(ValueError):
    """The current provider or model cannot carry an image on a direct route."""


def require_vision_route(client, provider, model):
    """Check the direct route used for a newly restored attachment."""
    routing = client.routing.settings()
    if routing.get("enabled") and any(routing.get(key) for key in ("default_pool", "default_lane", "classifier_chain")):
        raise ValueError("Use a direct vision model for image attachments")
    require_vision_model(client, provider, model)


def require_vision_model(client, provider, model):
    """Resolve a model whose chosen adapter declares support for inline image data."""
    from llmcore.exceptions import LLMCoreError

    try:
        adapter = client.get_provider(provider)
        model = model or adapter.default_model
        card = client.get_chat_model_card(adapter, model)
    except LLMCoreError as exc:
        raise VisionRouteUnavailable("The selected vision route is unavailable") from exc
    if (card is None or card.capabilities.vision is not True
            or getattr(adapter, "supports_inline_chat_image_data", False) is not True):
        raise VisionRouteUnavailable("Image attachments require a model with known vision support")
    return model


def decode_saved_image(image):
    if not isinstance(image, dict) or set(image) != {"data", "media_type"}:
        raise ValueError("The image has no self-contained saved bytes")
    encoded, mime = image["data"], image["media_type"]
    if (
        not isinstance(mime, str) or not _TYPE.fullmatch(mime)
        or not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3)
    ):
        raise ValueError("The saved image type or size is unsupported")
    try:
        raw = b64decode(encoded, validate=True)
    except (Error, ValueError):
        raise ValueError("The saved image encoding is invalid") from None
    if not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise ValueError("The saved image size is unsupported")
    return raw


def _record(message_id, index, image):
    raw = decode_saved_image(image)
    mime = image["media_type"]
    record = {"message_id": message_id, "index": index, "media_type": mime,
              "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    return {"ref": contract_digest(record), **record}


def validate_draft_images(images):
    """Bound a new prompt's inline bytes and handoff references before queueing."""
    if len(images) > MAX_IMAGES:
        raise ValueError(f"A prompt holds at most {MAX_IMAGES} images")
    size = 0
    for index, image in enumerate(images):
        if isinstance(image, dict) and set(image) == {"saved_ref"}:
            ref = image["saved_ref"]
            if not isinstance(ref, str) or not _REFERENCE.fullmatch(ref):
                raise ValueError("Use a saved image reference from the current handoff")
        else:
            size += _record("draft", index, image)["bytes"]
    if size > MAX_BYTES:
        raise ValueError("The draft images exceed 64 MiB in total")
    return size


def read_draft_image(path):
    try:
        source = Path(path).expanduser().resolve(strict=True)
    except RuntimeError as exc:
        raise ValueError("Could not resolve the selected image path") from exc
    with open_canonical_file(source) as stream:
        before = fstat(stream.fileno())
        if not S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_IMAGE_BYTES:
            raise ValueError("Choose a nonempty image file up to 20 MiB")
        header = stream.read(12)
        mime = draft_image_type(header)
        data = header + stream.read(MAX_IMAGE_BYTES + 1 - len(header))
        after = fstat(stream.fileno())
    if (len(data) != before.st_size
            or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise ValueError("The image changed while it was being read. Attach it again")
    return {"data": b64encode(data).decode("ascii"), "media_type": mime}


def draft_image_type(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Attach a PNG, JPEG, GIF or WebP image")


def can_snapshot_terminal_images(images):
    """Screen staged image headers without decoding whole attachments during routing."""
    for image in images:
        if not isinstance(image, dict) or set(image) != {"data", "media_type"}:
            return False
        try:
            # Sixteen base64 characters contain the twelve-byte format header.
            mime = draft_image_type(b64decode(image["data"][:16], validate=True))
        except (Error, TypeError, ValueError):
            return False
        if mime != image["media_type"]:
            return False
    return True


def encode_draft_image(data, *, expected_type=None):
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError("Choose a nonempty image up to 20 MiB")
    mime = draft_image_type(data)
    if expected_type is not None and expected_type != mime:
        raise ValueError("The image bytes do not match the offered media type")
    return {"data": b64encode(data).decode("ascii"), "media_type": mime}


def image_records(message, *, enabled=True):
    """Select only self-contained Wairu user attachments, or preserve the boundary."""
    media = {
        key for key in message.metadata if key.startswith("inline_") or key in {"content_parts", "attachments"}
    }
    if not media:
        return []
    if not enabled or media != {"inline_images"} or message.role != "user":
        raise ValueError("The message contains other media")
    images = message.metadata["inline_images"]
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError("The message has an unsupported inline image list")
    records, size = [], 0
    for index, image in enumerate(images):
        entry = _record(message.id, index, image)
        size += entry["bytes"]
        if size > MAX_BYTES:
            raise ValueError("The saved image list exceeds the cut limit")
        records.append(entry)
    return records


def render_images(records):
    if not records:
        return ""
    return (
        "\n\nSaved images were omitted from this request. Ask the operator to reattach an image "
        "with /image-ref REF when its visual details are needed.\n"
        + "\n".join(json_line({"ref": row["ref"], "source": row["message_id"], "index": row["index"],
                              "media_type": row["media_type"]}) for row in records)
    )


def recover_images(messages, records, refs):
    if not refs or len(refs) > MAX_IMAGES or any(not isinstance(ref, str) or not _REFERENCE.fullmatch(ref) for ref in refs):
        raise ValueError("Use a saved image reference from the current handoff")
    index = {row["ref"]: row for row in records}
    sources = {message.id: message for message in messages}
    result = []
    for ref in refs:
        row = index.get(ref)
        if row is None or row["message_id"] not in sources:
            raise ValueError("The image reference is unavailable in this conversation")
        message = sources[row["message_id"]]
        position = row["index"]
        candidates = message.metadata.get("inline_images", ())
        if not 0 <= position < len(candidates) or _record(message.id, position, candidates[position]) != row:
            raise ValueError("The saved image differs from its reviewed occurrence")
        result.append(dict(message.metadata["inline_images"][position]))
    return result
