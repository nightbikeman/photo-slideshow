"""Background scene classification + object/face detection via the LAN
inference services this project's README documents (image-service's
`/analyze` on port 8092, scene-service's `/classify` on port 8093 - see
`http://<inference-host>:8094/` for a combined API playground/docs page).
Purely optional and off unless `--inference-host` is set: any request
failure (host unreachable, timeout, service down) just leaves the EXIF
overlay's section showing "unavailable" rather than erroring.

`/analyze`'s detected faces (and objects) include a pixel `box`, rescaled
here back to the *uploaded* image's own dimensions - also powers the 'v'
face-highlight overlay in app.py, which additionally corrects for EXIF
orientation using the indexed PhotoEntry (see indexer.py's
`exif_orientation`), since this module's own re-encode never applies it."""

from __future__ import annotations

import io
import queue
import threading
from typing import TYPE_CHECKING

import requests
from PIL import Image
from PySide6.QtCore import QObject, Signal

from .image_render import MAX_DIMENSION as RESIZE_SERVICE_MAX_DIMENSION
from .indexer import PhotoEntry

if TYPE_CHECKING:
    from .resize_client import ResizeClient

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


def _encode_for_upload(
    entry: PhotoEntry, resize_client: "ResizeClient | None" = None
) -> tuple[bytes, float]:
    """Re-encodes the image as a downscaled JPEG - the services' own test
    page uploads File objects straight from a browser, but originals here
    may be HEIC or larger than the 8MB request cap PIL/Qt already had to
    handle for local display anyway. Retries once: intermittent single-shot
    HEIC decode failures have been observed under real usage (see
    app.py's load_pixmap) that succeeded on a bare retry.

    Also returns the factor to multiply any box coordinate the services
    return by to get back to this *uploaded* image's own pixel space
    (1.0 if no downscaling happened) - note this is deliberately not the
    original file's raw dimensions, since `Image.open` here (unlike
    app.py's `load_pixmap`) never applies EXIF auto-orientation; callers
    that need raw-file-space coordinates must separately correct for
    orientation using the indexed PhotoEntry.exif_orientation.

    When `resize_client` is given, this whole read+downscale is offloaded
    to the resize service instead of reading the file here directly - it
    downscales to its own MAX_DIMENSION (image_render.py's, not this
    module's), so the returned scale factor is computed from the *indexed*
    `entry.width`/`entry.height` rather than a dimension read back off the
    (never independently re-measured) bytes. For a video this only actually
    succeeds in remote-library mode (see build_identity_relative_path_map
    in resize_client.py); any failure (including a video's still-frame
    thumbnail being unresolvable outside that mode) falls back to reading
    the file locally, same posture as render_captioned_image."""
    if resize_client is not None:
        try:
            image_bytes = resize_client.render(entry, "", 0, correct_exif=False)
            orig_max = max(entry.width or 0, entry.height or 0)
            scale = 1.0 if orig_max <= RESIZE_SERVICE_MAX_DIMENSION else orig_max / RESIZE_SERVICE_MAX_DIMENSION
            return image_bytes, scale
        except Exception:
            pass  # fall through to reading the file locally below

    last_exc: Exception | None = None
    for _ in range(2):
        try:
            with Image.open(entry.display_source) as img:
                img = img.convert("RGB")
                scale = 1.0
                if max(img.size) > MAX_DIMENSION:
                    resize_factor = MAX_DIMENSION / max(img.size)
                    img = img.resize((max(1, round(img.width * resize_factor)), max(1, round(img.height * resize_factor))))
                    scale = 1.0 / resize_factor
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=JPEG_QUALITY)
                return buf.getvalue(), scale
        except Exception as exc:
            last_exc = exc
    raise last_exc


class InferenceService(QObject):
    resolved = Signal(str, object)  # entry.path, InferenceResult

    def __init__(self, host: str, image_port: int, scene_port: int, resize_client: "ResizeClient | None" = None, parent=None):
        super().__init__(parent)
        self._image_url = f"http://{host}:{image_port}/analyze"
        self._scene_url = f"http://{host}:{scene_port}/classify"
        self._resize_client = resize_client
        self._cache: dict[str, InferenceResult] = {}
        self._pending: set[str] = set()
        self._queue: queue.Queue[PhotoEntry] = queue.Queue()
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
            self._queue.put(entry)
        return None

    def is_busy(self) -> bool:
        """True while at least one photo's scene/object/face analysis is
        in flight - drives the busy-indicator spinner in app.py (see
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

            result = self._analyze(entry)
            self._cache[entry.path] = result
            self._pending.discard(entry.path)
            self.resolved.emit(entry.path, result)

    def _analyze(self, entry: PhotoEntry) -> InferenceResult:
        try:
            image_bytes, box_scale = _encode_for_upload(entry, self._resize_client)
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

        if box_scale != 1.0:
            for item in objects + faces:
                box = item.get("box")
                if box:
                    item["box"] = [v * box_scale for v in box]

        return InferenceResult(scenes=scenes, objects=objects, faces=faces, error="; ".join(errors) or None)
