"""Bounded still-image decoding and rendering for the AVUI artifact browser."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

from avui.core import Point
from avui.render import Color, Style

if TYPE_CHECKING:
    from PIL.Image import Image as PillowImage

IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/gif": "GIF", "image/webp": "WEBP"}
IMAGE_PREVIEW_BYTES = 20 * 1024 * 1024
IMAGE_PREVIEW_PIXELS = 24_000_000
_RASTER_SIDE = 256
_COLS, _ROWS = 120, 48
_MONO = " .:-=+*#%@"


class ImagePreviewError(ValueError):
    """A retained image could not be rendered within the preview contract."""


@dataclass(frozen=True)
class ArtifactImage:
    width: int
    height: int
    thumbnail: PillowImage


def decode_artifact_image(payload: bytes, media_type: str) -> ArtifactImage:
    image_format = IMAGE_FORMATS.get(media_type)
    if image_format is None or not 0 < len(payload) <= IMAGE_PREVIEW_BYTES:
        raise ImagePreviewError("Image preview requires a supported image of at most 20 MiB")
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ImagePreviewError("Image previews require Pillow in Wairu's TUI extra") from None

    try:
        with Image.open(BytesIO(payload), formats=[image_format]) as image:
            if image.width * image.height > IMAGE_PREVIEW_PIXELS or max(image.size) > 8192:
                raise ImagePreviewError("Image dimensions exceed the preview limit")
            ImageOps.exif_transpose(image, in_place=True)
            width, height = image.size
            image.thumbnail((_RASTER_SIDE, _RASTER_SIDE), Image.Resampling.LANCZOS)
            return ArtifactImage(width, height, image.convert("RGBA"))
    except ImagePreviewError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ImagePreviewError("The retained bytes could not be decoded as the catalog image format") from None


def _rgb(pixel, x, y):
    red, green, blue, alpha = pixel
    if alpha == 255:
        return red, green, blue
    background = 104 if (x // 4 + y // 4) % 2 else 144
    return tuple((channel * alpha + background * (255 - alpha) + 127) // 255 for channel in (red, green, blue))


def _luminance(rgb):
    red, green, blue = rgb
    return (54 * red + 183 * green + 19 * blue) // 256


def paint_artifact_image(painter, context, image: ArtifactImage, *, color: bool) -> None:
    from PIL.Image import Resampling

    available = context.size
    if not available.width or not available.height:
        return
    scale = min(min(available.width, _COLS) / image.width, (2 * min(available.height, _ROWS)) / image.height, 2)
    width, height = max(1, int(image.width * scale)), max(1, int(image.height * scale))
    left = (available.width - width) // 2
    top = (available.height - (height + 1) // 2) // 2
    with image.thumbnail.resize((width, height), Resampling.LANCZOS) as scaled:
        pixels = scaled.load()
        for y in range(0, height, 2):
            lower = min(y + 1, height - 1)
            for x in range(width):
                upper_rgb = _rgb(pixels[x, y], x, y)
                lower_rgb = _rgb(pixels[x, lower], x, lower)
                position = Point(left + x, top + y // 2)
                if color:
                    painter.put(position, "▀", 1, Style(fg=Color.rgb(*upper_rgb), bg=Color.rgb(*lower_rgb)))
                else:
                    light = (_luminance(upper_rgb) + _luminance(lower_rgb)) // 2
                    painter.put(position, _MONO[light * len(_MONO) // 256], 1, context.style)
