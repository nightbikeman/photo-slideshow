"""Background scene classification + object/face detection via the LAN
inference services this project's README documents (image-service's
`/analyze` on port 8092, scene-service's `/classify` on port 8093 - see
`http://<inference-host>:8094/` for a combined API playground/docs page).
Purely optional and off unless `--inference-host` is set: any request
failure (host unreachable, timeout, service down) just leaves the EXIF
overlay's section showing "unavailable" rather than erroring."""

from __future__ import annotations

import io
import queue
import threading

import requests
from PIL import Image
from PySide6.QtCore import QObject, Signal

from .indexer import PhotoEntry

MAX_DIMENSION = 1600  # downscaled before upload - keeps well under the services' 8MB cap and fast over WiFi
JPEG_QUALITY = 85
REQUEST_TIMEOUT = 20.0


class InferenceResult:
    __slots__ = ("scenes", "objects", "faces", "error")

    def __init__(
        self,
        scenes: list[dict] | None = None,
        objects: list[dict] | None = None,
        faces: list[dict] | None = None,
        error: str | None = None,
    ):
        self.scenes = scenes or []
        self.objects = objects or []
        self.faces = faces or []
        self.error = error


def _encode_for_upload(path: str) -> bytes:
    """Re-encodes the image as a downscaled JPEG - the services' own test
    page uploads File objects straight from a browser, but originals here
    may be HEIC or larger than the 8MB request cap PIL/Qt already had to
    handle for local display anyway. Retries once: intermittent single-shot
    HEIC decode failures have been observed under real usage (see
    app.py's load_pixmap) that succeeded on a bare retry."""
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if max(img.size) > MAX_DIMENSION:
                    scale = MAX_DIMENSION / max(img.size)
                    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=JPEG_QUALITY)
                return buf.getvalue()
        except Exception as exc:
            last_exc = exc
    raise last_exc


class InferenceService(QObject):
    resolved = Signal(str, object)  # entry.path, InferenceResult

    def __init__(self, host: str, image_port: int, scene_port: int, parent=None):
        super().__init__(parent)
        self._image_url = f"http://{host}:{image_port}/analyze"
        self._scene_url = f"http://{host}:{scene_port}/classify"
        self._cache: dict[str, InferenceResult] = {}
        self._pending: set[str] = set()
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()  # (entry.path, display_source)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def lookup(self, entry: PhotoEntry) -> InferenceResult | None:
        """Returns the cached result if known; otherwise enqueues a
        background analysis (whose result arrives via `resolved`) and
        returns None."""
        if entry.path in self._cache:
            return self._cache[entry.path]
        if entry.path not in self._pending:
            self._pending.add(entry.path)
            self._queue.put((entry.path, entry.display_source))
        return None

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                path, display_source = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            result = self._analyze(display_source)
            self._cache[path] = result
            self._pending.discard(path)
            self.resolved.emit(path, result)

    def _analyze(self, display_source: str) -> InferenceResult:
        try:
            image_bytes = _encode_for_upload(display_source)
        except Exception as exc:
            return InferenceResult(error=f"couldn't read image: {exc}")

        scenes: list[dict] = []
        objects: list[dict] = []
        faces: list[dict] = []
        errors: list[str] = []

        try:
            resp = requests.post(
                self._scene_url,
                files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            scenes = resp.json().get("scenes", [])
        except requests.RequestException as exc:
            errors.append(f"scene classifier: {exc}")

        try:
            resp = requests.post(
                self._image_url,
                files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            objects = data.get("objects", [])
            faces = data.get("faces", [])
        except requests.RequestException as exc:
            errors.append(f"object/face detector: {exc}")

        return InferenceResult(scenes=scenes, objects=objects, faces=faces, error="; ".join(errors) or None)
