"""Synthetic media shared by the terminal and browser artifact cases."""

from base64 import b64decode

# A 32 by 24 PNG with red above cyan. Keep it usable without an image SDK.
TWO_TONE_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAYCAIAAAAUMWhjAAAALUlEQVR4nGP8z0BbwERj80ct"
    "GLVg1IJhYQEjw3/alkZDP4hGLRi1YNQCOlgAAPewAyzuooIkAAAAAElFTkSuQmCC"
)
