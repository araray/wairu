"""Exercise verified image decoding and the AVUI pixels it produces."""

import asyncio
from io import BytesIO

import pytest
from avui import Application
from avui.backend import (
    BackendInfo,
    CapabilityProfile,
    ColorCapabilities,
    ColorLevel,
    HeadlessBackend,
    HeadlessConfig,
    UnicodeCapabilities,
)
from avui.core import Point, Size, Visibility
from avui.render import Color

from tests.unit.test_avui_app import wait_for
from wairu.host.artifact_access import ArtifactAccess
from wairu.sessions.journal import default_journal
from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch
from wairu.tui.artifact_browser import ArtifactBrowser
from wairu.tui.artifact_images import ImagePreviewError, decode_artifact_image

Image = pytest.importorskip("PIL.Image")


def picture_bytes():
    with Image.new("RGB", (32, 24), "red") as frame, BytesIO() as buffer:
        frame.paste((0, 255, 255), (0, 12, 32, 24))
        frame.save(buffer, format="PNG")
        return buffer.getvalue()


def test_image_preview_checks_mime_and_dimensions(monkeypatch):
    payload = picture_bytes()
    with pytest.raises(ImagePreviewError, match="catalog image format"):
        decode_artifact_image(payload, "image/jpeg")
    monkeypatch.setattr("wairu.tui.artifact_images.IMAGE_PREVIEW_PIXELS", 100)
    with pytest.raises(ImagePreviewError, match="dimensions"):
        decode_artifact_image(payload, "image/png")


def test_image_preview_uses_the_first_animation_frame():
    with Image.new("RGBA", (4, 4), "red") as first, Image.new("RGBA", (4, 4), "blue") as second, BytesIO() as buffer:
        first.save(buffer, format="GIF", save_all=True, append_images=[second])
        preview = decode_artifact_image(buffer.getvalue(), "image/gif")
    assert preview.thumbnail.getpixel((0, 0)) == (255, 0, 0, 255)


def test_image_preview_uses_the_jpeg_orientation():
    with Image.new("RGB", (4, 2), "red") as frame, BytesIO() as buffer:
        orientation = frame.getexif()
        orientation[274] = 6
        frame.save(buffer, format="JPEG", exif=orientation)
        preview = decode_artifact_image(buffer.getvalue(), "image/jpeg")
    assert (preview.width, preview.height) == (2, 4)


@pytest.mark.parametrize("level", [ColorLevel.TRUECOLOR, ColorLevel.MONO])
async def test_artifact_browser_paints_verified_pixels_and_can_return_to_bytes(tmp_path, monkeypatch, level):
    monkeypatch.setenv("HOME", str(tmp_path))
    stream, (valid, invalid) = await asyncio.to_thread(
        publish_artifact_batch, default_journal(), str(tmp_path), "media-fixture", kind="media",
        outputs=(ProducedArtifact("Two tones", "image/png", picture_bytes()),
                 ProducedArtifact("Bad PNG", "image/png", b"unexpected bytes")),
    )
    access = ArtifactAccess(str(tmp_path), "media", stream)
    with pytest.raises(ValueError, match="read byte limit"):
        await access.read_full(valid["artifact_id"], expected=valid["sha256"], max_bytes=1)
    size = Size(80, 24)
    profile = CapabilityProfile(
        backend=BackendInfo("headless", "1"), size=size,
        color=ColorCapabilities(level=level), unicode=UnicodeCapabilities(utf8=True),
    )
    backend = HeadlessBackend(HeadlessConfig(size), profile=profile)
    app = Application(id="artifact-image-test", title="Artifact test", backend=backend)
    browser = ArtifactBrowser(access, await access.catalog(), lambda: app.stop(reason="closed"))
    app.set_root(browser)
    run = asyncio.create_task(app.run_until_stopped())
    try:
        await wait_for(lambda: "Two tones" in backend.plain_text())
        browser.activate(valid["artifact_id"])
        await wait_for(lambda: "32x24 · verified image" in backend.plain_text())
        box = browser.image.content_rect
        canvas = backend.committed_canvas
        cells = [canvas.cell(Point(x, y)) for x in range(box.left, box.right) for y in range(box.top, box.bottom)]
        if level is ColorLevel.TRUECOLOR:
            colors = {cell.style.fg for cell in cells if cell.grapheme == "▀"}
            assert {Color.rgb(255, 0, 0), Color.rgb(0, 255, 255)} <= colors
        else:
            glyphs = {cell.grapheme for cell in cells}
            assert {":", "#"} <= glyphs and "▀" not in glyphs

        browser.activate("view-bytes")
        await wait_for(lambda: "SHA-256" in backend.plain_text())
        assert browser.image.visibility is Visibility.HIDDEN
        browser.activate("catalog")
        browser.activate(invalid["artifact_id"])
        await wait_for(lambda: "could not be decoded" in backend.plain_text())
        browser.activate("view-bytes")
        await wait_for(lambda: "75 6e 65 78" in backend.plain_text())
    finally:
        app.stop(reason="test complete")
        await run
