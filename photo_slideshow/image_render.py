"""Renders a photo entry (decode, rotate, downscale, optional caption bar)
to JPEG bytes. Kept dependency-light (Pillow + the optional resize_client
only - no PySide6, no pychromecast) since the standalone resize service
(resize_service.py) imports only this module, not all of chromecast.py's
Qt/casting machinery, when deployed to a LAN box that just does the
decode/resize/encode work and nothing else.

Shared by chromecast.py (casting) and web_viewer.py (serving photos to the
browser) - both pass an optional `resize_client` (see resize_client.py) to
offload this work to a beefier LAN box instead of doing it locally."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from .indexer import PhotoEntry

if TYPE_CHECKING:
    from .resize_client import ResizeClient

MAX_DIMENSION = 1920  # a TV (or browser) scales regardless; full-res transfer over WiFi just adds latency
CAPTION_FONT_SIZE = 20  # 2x Pillow's ~10px default bitmap font

# Raw EXIF orientation tag -> clockwise degrees needed to display upright.
# Shared with app.py's face overlay (_render_faces), which combines this with
# the user's manual 'r'-key rotation the same way this module does. Orientations
# 2/4/5/7 (mirrored) aren't representable as a pure rotation and are treated
# as "no correction" - rare in practice (camera/phone photos essentially
# never produce them).
_EXIF_ORIENTATION_ROTATION = {1: 0, 3: 180, 6: 90, 8: 270}


def render_captioned_image(
    entry: PhotoEntry,
    caption: str,
    rotation: int = 0,
    resize_client: "ResizeClient | None" = None,
    correct_exif: bool = True,
) -> bytes:
    """Opens the entry's displayable image (a video's still frame, or the
    photo itself), applies `rotation` degrees clockwise (matching the 'r'
    key's local-display rotation) - plus, when `correct_exif` is true, the
    photo's own EXIF orientation on top of that - downscales it, and draws
    `caption` as a semi-transparent bar across the bottom - baked into the
    pixels, since a Chromecast (or a plain <img> in the web viewer) is just
    displaying a static image file with no separate overlay layer.

    `correct_exif=False` is for a caller (the kiosk's own on-screen display)
    that already does its own EXIF + rotation correction cheaply client-side
    on the decoded pixmap and just wants the raw decoded frame, undisturbed,
    to transform itself - baking rotation in twice would double it up.

    If `resize_client` is given, this work is offloaded to it first; any
    failure (network, service down, no relative-path mapping) falls back to
    doing it locally below, same as this project's other optional LAN
    services. For a video, offloading only actually succeeds in
    remote-library mode - see build_identity_relative_path_map in
    resize_client.py - since otherwise the still-frame thumbnail is a
    machine-local cache file the resize service can't resolve, and this
    correctly falls back to reading it directly instead."""
    if resize_client is not None:
        try:
            return resize_client.render(entry, caption, rotation, correct_exif=correct_exif)
        except Exception:
            pass

    total_rotation = rotation
    if correct_exif:
        total_rotation = (_EXIF_ORIENTATION_ROTATION.get(entry.exif_orientation, 0) + rotation) % 360

    with Image.open(entry.display_source) as img:
        img = img.convert("RGB")
        if total_rotation:
            img = img.rotate(-total_rotation, expand=True)  # PIL rotates counterclockwise for positive angles
        if max(img.size) > MAX_DIMENSION:
            scale = MAX_DIMENSION / max(img.size)
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))

        if caption:
            font = ImageFont.load_default(size=CAPTION_FONT_SIZE)
            bar_height = max(40, img.height // 18, int(CAPTION_FONT_SIZE * 1.8))
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            draw.rectangle([0, img.height - bar_height, img.width, img.height], fill=(0, 0, 0, 140))
            text_y = img.height - bar_height + (bar_height - CAPTION_FONT_SIZE) // 2
            draw.text((16, text_y), caption, fill="white", font=font)
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def render_error_placeholder(message: str, size: tuple[int, int] = (1280, 720)) -> bytes:
    """A plain dark JPEG with `message` centered - for a caller (the web
    viewer's /photo/ endpoint, casting) that needs to hand back *some*
    valid image bytes even when a photo couldn't be rendered at all
    (remote-library mode - see config.py's `remote_library` - with the
    resize service unreachable and no local file to fall back to)."""
    img = Image.new("RGB", size, (20, 20, 20))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=CAPTION_FONT_SIZE)
    left, top, right, bottom = draw.textbbox((0, 0), message, font=font)
    text_w, text_h = right - left, bottom - top
    draw.text(((size[0] - text_w) / 2, (size[1] - text_h) / 2), message, fill="white", font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()
