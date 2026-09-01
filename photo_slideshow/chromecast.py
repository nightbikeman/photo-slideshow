"""Casts the current photo (with a burned-in date/location caption) to a
named Chromecast on the local network, via its own Default Media Receiver.
Not a screen mirror or video stream - a fresh image URL is pushed each time
the slideshow advances, so it's just as cheap as serving a JPEG."""

from __future__ import annotations

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QObject, Signal

from .download_server import local_ip
from .indexer import PhotoEntry

try:
    import pychromecast

    _HAVE_PYCHROMECAST = True
except ImportError:
    _HAVE_PYCHROMECAST = False

MAX_DIMENSION = 1920  # the TV scales regardless; full-res transfer over WiFi just adds latency
CAPTION_FONT_SIZE = 20  # 2x Pillow's ~10px default bitmap font


def render_captioned_image(entry: PhotoEntry, caption: str, rotation: int = 0) -> bytes:
    """Opens the entry's displayable image (a video's still frame, or the
    photo itself), applies `rotation` degrees clockwise (matching the 'r'
    key's local-display rotation), downscales it, and draws `caption` as a
    semi-transparent bar across the bottom - baked into the pixels, since
    the Chromecast is just displaying a static image file with no separate
    overlay layer."""
    with Image.open(entry.display_source) as img:
        img = img.convert("RGB")
        if rotation:
            img = img.rotate(-rotation, expand=True)  # PIL rotates counterclockwise for positive angles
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


class _CurrentImageServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler_cls):
        super().__init__(address, handler_cls)
        self.image_bytes: bytes | None = None
        self.image_counter = 0
        self.lock = threading.Lock()

    def set_image(self, data: bytes) -> int:
        with self.lock:
            self.image_counter += 1
            self.image_bytes = data
            return self.image_counter


class _Handler(BaseHTTPRequestHandler):
    server: "_CurrentImageServer"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        with self.server.lock:
            data = self.server.image_bytes
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class CastSession(QObject):
    status_changed = Signal(str)

    def __init__(self, port: int):
        super().__init__()
        self.port = port
        self._cast = None
        self._browser = None
        self._server: _CurrentImageServer | None = None
        self._server_thread: threading.Thread | None = None
        self._pending_image: bytes | None = None
        self._pending_lock = threading.Lock()

    def start(self, name: str):
        threading.Thread(target=self._start_worker, args=(name,), daemon=True).start()

    def _start_worker(self, name: str):
        if not _HAVE_PYCHROMECAST:
            self.status_changed.emit("Cast error: pychromecast not installed")
            return

        self.status_changed.emit(f"Connecting to {name}…")
        try:
            chromecasts, browser = pychromecast.get_listed_chromecasts(friendly_names=[name], discovery_timeout=10)
        except Exception as exc:
            self.status_changed.emit(f"Cast error: {exc}")
            return

        if not chromecasts:
            browser.stop_discovery()
            self.status_changed.emit(f"Cast error: {name!r} not found on the network")
            return

        cast = chromecasts[0]
        try:
            cast.wait(timeout=10)
        except Exception as exc:
            browser.stop_discovery()
            self.status_changed.emit(f"Cast error: {exc}")
            return

        self._cast = cast
        self._browser = browser
        self._server = _CurrentImageServer(("0.0.0.0", self.port), _Handler)
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()
        self.status_changed.emit(f"Casting to {name}")

        # a push() requested before the connection finished is remembered
        # here rather than lost - `start()` and `push()` both run on their
        # own background threads, so whichever completes first shouldn't
        # matter to the caller.
        with self._pending_lock:
            pending = self._pending_image
        if pending is not None:
            self._send(pending)

    def push(self, image_bytes: bytes):
        with self._pending_lock:
            self._pending_image = image_bytes
        threading.Thread(target=self._push_worker, args=(image_bytes,), daemon=True).start()

    def _push_worker(self, image_bytes: bytes):
        if self._server is None or self._cast is None:
            return  # not connected yet - _start_worker will send this once it is
        self._send(image_bytes)

    def _send(self, image_bytes: bytes):
        version = self._server.set_image(image_bytes)
        url = f"http://{local_ip()}:{self.port}/{version}.jpg"
        try:
            self._cast.media_controller.play_media(
                url, "image/jpeg", stream_type=pychromecast.STREAM_TYPE_BUFFERED
            )
        except Exception as exc:
            self.status_changed.emit(f"Cast error: {exc}")

    def stop(self):
        if self._cast is not None:
            try:
                self._cast.media_controller.stop()
                self._cast.quit_app()
            except Exception:
                pass
            self._cast = None
        if self._browser is not None:
            self._browser.stop_discovery()
            self._browser = None
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        self.status_changed.emit("Casting stopped")
