"""Background best-guess orientation classification via the LAN
orientation-service this project's README documents (`/classify-orientation`
on port 8096 - the sibling of the image/scene/classify services inference.py
and classify.py already talk to on the same box; see
`http://<inference-host>:8094/` for a combined API playground/docs page).

Purely optional and off unless --inference-host is set. app.py has two
different callers of this: _maybe_guess_orientation (only for photos with
no usable EXIF orientation tag - a photo whose EXIF already says how to
display it is never auto-corrected, regardless of what this service would
say about it) actually applies a confident-enough guess and remembers that
permanently; the 'i' overlay's orientation line (_orientation_lines) just
shows the raw guess for whatever photo is on screen, EXIF-known or not, so
its accuracy can be judged by eye before trusting it."""

from __future__ import annotations

import queue
import threading
from typing import TYPE_CHECKING

import requests
from PySide6.QtCore import QObject, Signal

from .inference import _encode_for_upload
from .indexer import PhotoEntry

if TYPE_CHECKING:
    from .resize_client import ResizeClient

REQUEST_TIMEOUT = 20.0


class OrientationResult:
    __slots__ = ("rotation_degrees", "confidence", "error")

    def __init__(self, rotation_degrees: int = 0, confidence: float = 0.0, error: str | None = None):
        self.rotation_degrees = rotation_degrees  # clockwise degrees to apply to correct the image, 0/90/180/270
        self.confidence = confidence  # 0..1
        self.error = error


class OrientationService(QObject):
    resolved = Signal(str, object)  # entry.path, OrientationResult

    def __init__(self, host: str, port: int, resize_client: "ResizeClient | None" = None, parent=None):
        super().__init__(parent)
        self._url = f"http://{host}:{port}/classify-orientation"
        self._resize_client = resize_client
        self._cache: dict[str, OrientationResult] = {}
        self._pending: set[str] = set()
        self._queue: queue.Queue[PhotoEntry] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def request(self, entry: PhotoEntry):
        """Enqueues a background orientation guess for `entry` unless
        already cached or in flight; the result arrives via `resolved`.
        Fire-and-forget - _maybe_guess_orientation tracks which photos have
        already been asked itself (persisted in prefs.py's "oriented" set,
        so a given photo is asked at most once ever, not just once per
        process); this instance's own cache exists for `lookup` below."""
        if entry.path in self._cache or entry.path in self._pending:
            return
        self._pending.add(entry.path)
        self._queue.put(entry)

    def lookup(self, entry: PhotoEntry) -> OrientationResult | None:
        """Returns the cached result if this photo has already been asked
        about (by either caller - request() or lookup() itself); otherwise
        enqueues a background guess the same way request() does and
        returns None. Used by the 'i' overlay's orientation line, which
        wants to show a raw guess for every photo, not just the ones
        _maybe_guess_orientation would ever act on."""
        if entry.path in self._cache:
            return self._cache[entry.path]
        self.request(entry)
        return None

    def is_busy(self) -> bool:
        """True while at least one photo's orientation guess is in flight -
        drives the busy-indicator spinner in app.py (see
        SlideshowWindow._any_service_busy)."""
        return bool(self._pending)

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                entry = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            result = self._classify(entry)
            self._cache[entry.path] = result
            self._pending.discard(entry.path)
            self.resolved.emit(entry.path, result)

    def _classify(self, entry: PhotoEntry) -> OrientationResult:
        try:
            image_bytes, _box_scale = _encode_for_upload(entry, self._resize_client)
        except Exception as exc:
            return OrientationResult(error=f"couldn't read image: {exc}")

        try:
            resp = requests.post(
                self._url,
                files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            return OrientationResult(
                rotation_degrees=int(round(float(data.get("rotation_degrees", 0)))) % 360,
                confidence=float(data.get("confidence", 0.0)),
            )
        except requests.RequestException as exc:
            return OrientationResult(error=str(exc))
