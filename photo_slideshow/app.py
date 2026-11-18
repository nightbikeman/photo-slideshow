"""Fullscreen photo slideshow: shows photos in random (non-repeating-until-
exhausted) order with a caption showing date + place name (or a location
the user entered with 'e') and any user-entered description."""

from __future__ import annotations

import html
import random
import sys
from datetime import datetime, time as dt_time
from pathlib import Path

import qrcode
from PIL import Image
from PySide6.QtCore import (
    QEasingCurve, QEvent, QObject, QPropertyAnimation, QRectF, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal,
)
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QScrollArea, QVBoxLayout, QWidget,
)

from .chromecast import CastSession, render_captioned_image
from .chromecast import _HAVE_PYCHROMECAST as HAVE_PYCHROMECAST
from .classify import ClassifyService, Suggestion
from .download_server import DownloadServer, local_ip
from .geocode import Geocoder, cache_key
from .image_render import _EXIF_ORIENTATION_ROTATION, render_error_placeholder
from .indexer import (
    PhotoEntry,
    Playlist,
    build_relative_index,
    format_date as _format_date,
    read_exif_dump,
    read_video_metadata_dump,
)
from .inference import InferenceResult, InferenceService
from .orientation import OrientationResult, OrientationService
from .places import PlacesService, describe_place, format_place, place_labels
from .prefs import format_partial_date, parse_partial_date, partial_date_to_input, save_prefs
from .prefs_client import PrefsClient
from .remote_control import RemoteControlServer
from .resize_client import ResizeClient, build_identity_relative_path_map

PRELOAD_CACHE_SIZE = 4
DETAILS_MAX_LENGTH = 2000  # the prefs service's own maxLength for location/description
FILTER_PAGE_ROWS = 15  # rows shown per page in the 'f'/'l' picker; PgUp/PgDn and paging both step by this
PLACE_SUGGESTIONS_REBUILD_MS = 2000  # coalesces a sweep's thousands of resolutions into occasional rebuilds
VIDEO_BURST_DEBOUNCE_MS = 250  # only actually touch the video player once the user has settled on an entry
# for at least this long - rapid-fire navigation (e.g. holding an arrow key) must never call
# QMediaPlayer.setSource() faster than this. Observed on kiwi: hammering right-arrow through a run of
# video entries fired setSource() far faster than the Pi's hardware H.264 decoder could actually tear
# down and reinitialize per call (visible as a climbing v4l2h264dec<N> instance count and eventual
# "Could not change state... to PAUSED ASYNC" pipeline failures in the log), which correlated with
# mmc0 kernel errors and the whole machine - not just the app - locking up.

# Explicit colors for every dialog: as a child of the slideshow window, a
# dialog inherits its "background-color: black" stylesheet but not a
# matching text color, leaving Qt's default black-on-black.
DIALOG_STYLESHEET = (
    "QDialog, QMessageBox { background-color: #222; }"
    "QLabel { color: white; background: transparent; font-size: 16px; }"
    "QLineEdit { color: white; background-color: #3a3a3a; border: 1px solid #777; "
    "border-radius: 4px; padding: 6px; font-size: 16px; }"
    "QLineEdit:focus { border-color: #4a9eff; }"
    "QPushButton { color: white; background-color: #3a3a3a; border: 1px solid #777; "
    "border-radius: 4px; padding: 6px 18px; font-size: 15px; }"
    "QPushButton:default { border-color: #4a9eff; }"
)

HELP_TEXT = """Keyboard shortcuts

→          next photo
←          previous photo
Space / p  pause / resume
r          rotate current photo 90° clockwise (remembered permanently)
x          hide current photo - never shown again (remembered permanently)
e          enter a location/description/date for the current photo (remembered permanently;
           they replace the GPS place name and photo date in the caption)
i          toggle photo info (EXIF/video metadata + scene/face/orientation detection + QR download code)
f          filter photos by scene/object/face keyword and/or location
           (in the picker: Space checks/unchecks several, Enter applies them)
l          filter photos by hill / national park or other protected area (needs --places-host)
v          highlight and label faces on the current photo (needs --inference-host)
c          cast current photo to Chromecast
w          show/hide a QR code linking to the independent web viewer
           (a separate browsable slideshow, see web_main.py)
n          show only recently-taken photos (press again for all photos)
h          toggle this help
Esc / q    quit (asks to confirm)

While casting, a QR code near the top-left links to a mobile
web remote with buttons for all of the above except e and help."""


def _display_path(entry: PhotoEntry) -> str:
    return entry.display_source


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Converts a Pillow image to a QPixmap via raw RGB bytes."""
    img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    qimage = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())  # copy(): QImage doesn't own `data`, which goes out of scope on return


def load_pixmap(
    path: str, entry: PhotoEntry | None = None, resize_client: "ResizeClient | None" = None
) -> QPixmap | None:
    """Loads an image file as a raw (not EXIF-rotated) QPixmap - EXIF
    orientation and the manual 'r'-key rotation are both applied later, in
    _apply_pixmap, combined into one QTransform exactly like the face
    overlay already does (_render_faces) - so it doesn't matter here
    whether the pixmap came from a local decode or the branch below.

    When `entry`/`resize_client` are given, fetches the already-decoded/
    downscaled frame from the resize service first - offloads slow local
    disk/CPU work (e.g. NFS + a weak CPU) to a beefier LAN box. Any failure
    (network, service down, no relative-path mapping - e.g. a video outside
    remote-library mode, whose still-frame thumbnail is a machine-local
    cache file the resize service can't resolve) falls through to the local
    decode below, same posture as this project's other optional LAN
    services.

    The local decode falls back to Pillow (needed for formats like HEIC
    that Qt can't decode on its own) and retries once on failure - observed
    intermittent single-shot decode failures for HEIC under real usage (not
    reproducible in isolation or under deliberate concurrency stress, so
    likely a transient hiccup in the underlying libheif binding) that
    succeeded on a bare retry."""
    if resize_client is not None and entry is not None:
        try:
            data = resize_client.render(entry, "", 0, correct_exif=False)
            pixmap = QPixmap()
            if pixmap.loadFromData(data):
                return pixmap
        except Exception:
            pass  # fall through to the local decode below

    reader = QImageReader(path)
    image = reader.read()
    if not image.isNull():
        return QPixmap.fromImage(image)

    last_exc: Exception | None = None
    for _ in range(2):
        try:
            with Image.open(path) as img:
                return pil_to_qpixmap(img.convert("RGB"))
        except Exception as exc:
            last_exc = exc
    print(f"load_pixmap: giving up on {path!r} after retry: {last_exc!r}", file=sys.stderr)
    return None


class _PreloadSignal(QObject):
    done = Signal(str, object)  # path, QPixmap|None


class _PreloadTask(QRunnable):
    def __init__(
        self, path: str, signal: _PreloadSignal, entry: PhotoEntry | None = None,
        resize_client: "ResizeClient | None" = None,
    ):
        super().__init__()
        self._path = path
        self._signal = signal
        self._entry = entry
        self._resize_client = resize_client

    def run(self):
        self._signal.done.emit(self._path, load_pixmap(self._path, self._entry, self._resize_client))


def _rotate_point(x: float, y: float, w: float, h: float, rotation: int) -> tuple[float, float]:
    """Maps (x, y) in a pre-rotation w x h image into the post-rotation
    image's coordinate space - matches _apply_pixmap's
    QTransform().rotate(rotation), which is applied before scaling."""
    if rotation == 90:
        return h - y, x
    if rotation == 180:
        return w - x, h - y
    if rotation == 270:
        return y, w - x
    return x, y


def _clamp_label_position(
    label_w: float, label_h: float, box_x1: float, box_y1: float, container_w: float, container_h: float
) -> tuple[float, float]:
    """Returns the (left, top) position for a face label of size label_w x
    label_h normally sitting just above a box's top-left corner
    (box_x1, box_y1), clamped to stay fully inside a container_w x
    container_h area - a box near the top edge would otherwise push the
    label above y=0 (clipped and invisible), and one near the right edge
    would push it past the right edge."""
    left = box_x1
    top = box_y1 - label_h
    if top < 0:
        top = box_y1  # no room above the box - drop it just inside instead
    if left + label_w > container_w:
        left = container_w - label_w
    if left < 0:
        left = 0
    return left, top


class _FaceOverlay(QWidget):
    """Transparent overlay drawn over the currently-displayed photo,
    showing each face image-service's live `/analyze` endpoint detected
    (see inference.py) as a box + name. Geometry is kept in sync with the
    actual (scaled, letterboxed, rotated) displayed image rect by the
    owning window - see SlideshowWindow._position_face_overlay()."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._faces: list[dict] = []
        self._orig_size = (0, 0)
        self._rotation = 0

    def set_faces(self, faces: list[dict], orig_width: int, orig_height: int, rotation: int):
        self._faces = faces
        self._orig_size = (orig_width, orig_height)
        self._rotation = rotation
        self.update()

    def paintEvent(self, event):
        w, h = self._orig_size
        if not w or not h or not self.width() or not self.height():
            return
        rw, rh = (h, w) if self._rotation in (90, 270) else (w, h)
        scale_x = self.width() / rw
        scale_y = self.height() / rh
        painter = QPainter(self)
        for face in self._faces:
            box = face.get("box")
            if not box:
                continue
            x1, y1 = _rotate_point(box[0], box[1], w, h, self._rotation)
            x2, y2 = _rotate_point(box[2], box[3], w, h, self._rotation)
            rx1, rx2 = sorted((x1 * scale_x, x2 * scale_x))
            ry1, ry2 = sorted((y1 * scale_y, y2 * scale_y))
            name = face.get("name")
            pen_color = Qt.GlobalColor.yellow if name else Qt.GlobalColor.gray
            painter.setPen(QPen(pen_color, 2))
            painter.drawRect(QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1))
            text = f"{name or 'Unknown'} {face.get('confidence', 0) * 100:.0f}%"
            label_size = painter.fontMetrics().boundingRect(text).adjusted(-4, -2, 4, 2).size()
            left, top = _clamp_label_position(
                label_size.width(), label_size.height(), rx1, ry1, self.width(), self.height()
            )
            text_rect = QRectF(left, top, label_size.width(), label_size.height())
            painter.fillRect(text_rect, QColor(0, 0, 0, 180))
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)


BUSY_SPINNER_FRAMES = ["|", "/", "-", "\\"]  # plain ASCII - Unicode glyph rendering has been flaky on kiwi's
# Raspberry Pi font setup (see the pause badge's "⏸" symbol), so this avoids that class of bug entirely.


class SlideshowWindow(QWidget):
    def __init__(
        self,
        entries: list[PhotoEntry],
        interval_ms: int,
        fade_ms: int,
        geocode_cache_path: Path,
        user_agent: str,
        prefs_path: Path | None = None,
        prefs_client: PrefsClient | None = None,
        rotation_by_path: dict[str, int] | None = None,
        hidden_paths: set[str] | None = None,
        oriented_paths: set[str] | None = None,
        location_by_path: dict[str, str] | None = None,
        description_by_path: dict[str, str] | None = None,
        date_by_path: dict[str, str] | None = None,
        photo_root: Path | None = None,
        active_hours: tuple[dt_time, dt_time] | None = None,
        download_enabled: bool = True,
        download_port: int = 8420,
        download_ttl: float = 300.0,
        chromecast_name: str | None = None,
        chromecast_port: int = 8421,
        remote_control_enabled: bool = True,
        remote_control_port: int = 8422,
        web_viewer_port: int = 8423,
        inference_host: str | None = None,
        inference_image_port: int = 8092,
        inference_scene_port: int = 8093,
        inference_classify_port: int = 8095,
        inference_orientation_port: int = 8096,
        orientation_min_confidence: float = 0.6,
        resize_host: str | None = None,
        resize_port: int = 8424,
        places_host: str | None = None,
        places_port: int = 8100,
        video_burst_seconds: float = 5.0,
        video_burst_exclude_category: list[str] | None = None,
        recent_count: int = 200,
    ):
        super().__init__()
        self.setWindowTitle("Photo Slideshow")
        self.setStyleSheet("background-color: black;")
        # Plain QWidget defaults to Qt.NoFocus, so without this, whether
        # keyPressEvent ever fires is basically down to luck - implicit
        # focus assignment on show, easily lost after the quit-confirmation
        # dialog closes or the window loses/regains OS-level activation.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.fade_ms = fade_ms
        self.interval_ms = interval_ms
        self.active_hours = active_hours
        self.blanked = False
        self.recent_count = recent_count
        self.download_ttl = download_ttl
        self.web_viewer_port = web_viewer_port

        self.download_server: DownloadServer | None = None
        if download_enabled:
            try:
                self.download_server = DownloadServer(download_port)
                self.download_server.start()
            except OSError:
                self.download_server = None  # e.g. port already in use - QR section just won't appear

        self.chromecast_name = chromecast_name
        self.casting = False
        self.cast_session: CastSession | None = None
        if chromecast_name and HAVE_PYCHROMECAST:
            self.cast_session = CastSession(chromecast_port)
            self.cast_session.status_changed.connect(self._on_cast_status)

        self.remote_control: RemoteControlServer | None = None
        if remote_control_enabled:
            try:
                self.remote_control = RemoteControlServer(remote_control_port)
                self.remote_control.set_state(cast_available=self.cast_session is not None)
                self.remote_control.command.connect(self._on_remote_command)
                self.remote_control.filter_selected.connect(self._on_remote_filter_selected)
                self.remote_control.start()
            except OSError:
                self.remote_control = None  # e.g. port already in use

        self.prefs_path = prefs_path
        self.prefs_client = prefs_client
        self.hidden_paths: set[str] = set(hidden_paths or set())
        self.oriented_paths: set[str] = set(oriented_paths or set())
        self.location_by_path: dict[str, str] = dict(location_by_path or {})
        self.description_by_path: dict[str, str] = dict(description_by_path or {})
        self.date_by_path: dict[str, str] = dict(date_by_path or {})
        self.orientation_min_confidence = orientation_min_confidence

        self.all_entries = entries
        self._entry_by_path: dict[str, PhotoEntry] = {e.path: e for e in entries}
        self.photo_root = photo_root
        self._entries_by_relative_path = build_relative_index(entries, photo_root)
        self._relative_path_by_path = (
            {entry.path: rel for rel, entry in self._entries_by_relative_path.items()}
            if photo_root is not None
            else build_identity_relative_path_map(entries)
        )
        self.resize_client = ResizeClient(resize_host, resize_port, self._relative_path_by_path) if resize_host else None
        self.playlist = Playlist(entries)
        self.history: list[PhotoEntry] = []
        self.hist_pos = -1
        self.rotation_by_path: dict[str, int] = dict(rotation_by_path or {})

        self.geocoder = Geocoder(geocode_cache_path, user_agent)
        self.geocoder.resolved.connect(self._on_geocode_resolved)
        self.geocoder.resolved.connect(self._on_location_resolved)
        self.has_locations = bool(self.location_by_path) or any(e.lat is not None and e.lon is not None for e in entries)

        self.places: PlacesService | None = None
        self._place_suggestions: list[Suggestion] = []  # hills + areas, for the 'l' picker
        self._place_rebuild_timer = QTimer(self)
        self._place_rebuild_timer.setSingleShot(True)
        self._place_rebuild_timer.timeout.connect(self._on_place_suggestions_stale)
        if places_host:
            self.places = PlacesService(places_host, places_port, geocode_cache_path.parent / "places-cache.json")
            self.places.resolved.connect(self._on_places_resolved)
            self.places.sweep_finished.connect(self._on_place_suggestions_stale)

        self.inference: InferenceService | None = None
        if inference_host:
            self.inference = InferenceService(
                inference_host, inference_image_port, inference_scene_port, resize_client=self.resize_client
            )
            self.inference.resolved.connect(self._on_inference_resolved)

        self.orientation: OrientationService | None = None
        if inference_host:
            self.orientation = OrientationService(
                inference_host, inference_orientation_port, resize_client=self.resize_client
            )
            self.orientation.resolved.connect(self._on_orientation_resolved)

        self.active_filter: list[Suggestion] | None = None  # None = no filter; a non-empty list = union of these
        self._active_filter_count = 0
        self._pending_filter_keys: set[str] = set()  # labels of self._active_filter_request still awaiting a fetch
        self._active_filter_request: list[Suggestion] = []
        self._filter_match_paths: set[str] = set()  # entry.path values matched so far for the in-flight apply
        self._filter_selected: set[tuple[str, str]] = set()  # (label, kind) pairs checked in the open picker
        self._categories_error: str | None = None
        self._filter_suggestions: list[Suggestion] = []  # merged classify categories + resolved locations
        self.classify: ClassifyService | None = None
        if inference_host:
            self.classify = ClassifyService(inference_host, inference_classify_port, video_burst_exclude_category)
            self.classify.categories_loaded.connect(self._on_categories_loaded)
            self.classify.categories_failed.connect(self._on_categories_failed)
            self.classify.filter_resolved.connect(self._on_filter_resolved)
            self.classify.filter_failed.connect(self._on_filter_failed)
            self.classify.ensure_categories_loading()
            self.classify.ensure_video_exclusions_loading()

        self.face_overlay_visible = False

        self._filter_picker_mode = "all"  # "all" for 'f', "places" for 'l' - which list the shared picker shows
        self._rebuild_place_suggestions()
        self._rebuild_filter_suggestions()  # seeds remote control's word list with whatever's already cached
        if self.places is not None:
            self.places.start_sweep(entries)

        self.video_burst_ms = int(video_burst_seconds * 1000)
        self.video_burst_enabled = video_burst_seconds > 0
        self._video_exclude_categories = video_burst_exclude_category or []
        self._current_interval_ms = interval_ms
        self._bursting = False
        # Lazily constructed on first actual burst (see _ensure_video_player)
        # rather than unconditionally here - most runs of this window never
        # play a single video, so there's no reason to spin up a Qt
        # Multimedia backend for every instance.
        self.video_player: QMediaPlayer | None = None
        self.video_sink: QVideoSink | None = None

        self.thread_pool = QThreadPool.globalInstance()
        self._preload_signal = _PreloadSignal()
        self._preload_signal.done.connect(self._on_preloaded)
        self._pixmap_cache: dict[str, QPixmap | None] = {}
        self._inflight_preloads: set[str] = set()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.opacity_effect = QGraphicsOpacityEffect(self.image_label)
        self.image_label.setGraphicsEffect(self.opacity_effect)
        self.opacity_effect.setOpacity(1.0)

        self.caption_label = QLabel(self)
        self.caption_label.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 140); "
            "padding: 10px 16px; font-size: 16px;"
        )
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.pause_label = QLabel("⏸  Paused", self)
        self.pause_label.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 10px 18px; font-size: 18px; font-weight: bold; border-radius: 6px;"
        )
        self.pause_label.hide()

        self.busy_indicator = QLabel(self)
        self.busy_indicator.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 4px 10px; font-size: 16px; font-weight: bold; border-radius: 6px;"
        )
        self.busy_indicator.hide()
        self._busy_frame = 0
        self.busy_timer = QTimer(self)
        self.busy_timer.timeout.connect(self._tick_busy_indicator)
        self.busy_timer.start(250)

        self.video_badge = QLabel("▶", self)
        self.video_badge.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 6px 10px; font-size: 16px; font-weight: bold; border-radius: 6px;"
        )
        self.video_badge.hide()

        self.face_overlay = _FaceOverlay(self)
        self.face_overlay.hide()

        self.face_status_badge = QLabel(self)
        self.face_status_badge.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 10px 18px; font-size: 14px; font-weight: bold; border-radius: 6px;"
        )
        self.face_status_badge.hide()

        self.cast_badge = QLabel(self)
        self.cast_badge.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 10px 18px; font-size: 16px; font-weight: bold; border-radius: 6px;"
        )
        self.cast_badge.hide()

        self.remote_qr_label = QLabel(self)
        self.remote_qr_label.setStyleSheet("background-color: rgba(0, 0, 0, 160); padding: 8px; border-radius: 6px;")
        self.remote_qr_label.hide()
        self.remote_qr_caption = QLabel("Scan to remote control", self)
        self.remote_qr_caption.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 4px 8px; font-size: 11px; border-radius: 4px;"
        )
        self.remote_qr_caption.hide()

        self.web_qr_visible = False
        self.web_qr_label = QLabel(self)
        self.web_qr_label.setStyleSheet("background-color: rgba(0, 0, 0, 160); padding: 8px; border-radius: 6px;")
        self.web_qr_label.hide()
        self.web_qr_caption = QLabel("Scan to browse photos on your phone", self)
        self.web_qr_caption.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 4px 8px; font-size: 11px; border-radius: 4px;"
        )
        self.web_qr_caption.hide()

        self.help_visible = False
        self.help_label = QLabel(HELP_TEXT, self)
        self.help_label.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 210); "
            "padding: 24px 32px; font-size: 16px; font-family: monospace; border-radius: 8px;"
        )
        self.help_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.help_label.hide()

        self.blank_overlay = QWidget(self)
        self.blank_overlay.setStyleSheet("background-color: black;")
        self.blank_overlay.hide()

        self.exif_visible = False
        self.exif_content = QLabel()
        self.exif_content.setStyleSheet(
            "color: white; background-color: transparent; padding: 16px; "
            "font-family: monospace; font-size: 13px;"
        )
        self.exif_content.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.exif_content.setWordWrap(True)

        self.qr_label = QLabel()
        self.qr_label.setStyleSheet("background-color: transparent;")
        self.qr_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.qr_caption = QLabel()
        self.qr_caption.setStyleSheet("color: white; background-color: transparent; font-size: 11px;")
        self.qr_caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.qr_caption.setWordWrap(True)
        self.qr_caption.setFixedWidth(220)

        qr_container = QWidget()
        qr_layout = QVBoxLayout(qr_container)
        qr_layout.addWidget(self.qr_label)
        qr_layout.addWidget(self.qr_caption)

        exif_container = QWidget()
        exif_layout = QHBoxLayout(exif_container)
        exif_layout.addWidget(self.exif_content, 1)
        exif_layout.addWidget(qr_container, 0, Qt.AlignmentFlag.AlignTop)

        self.exif_panel = QScrollArea(self)
        self.exif_panel.setWidget(exif_container)
        self.exif_panel.setWidgetResizable(True)
        self.exif_panel.setStyleSheet("QScrollArea { background-color: rgba(0, 0, 0, 200); border: none; }")
        self.exif_panel.viewport().setStyleSheet("background: transparent;")
        self.exif_panel.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # never steal keyboard focus from the window itself
        self.exif_panel.hide()

        self.filter_picker_visible = False
        self._filter_cursor = 0
        self.filter_content = QLabel()
        self.filter_content.setTextFormat(Qt.TextFormat.RichText)
        self.filter_content.setStyleSheet(
            "color: white; background-color: transparent; padding: 16px; "
            "font-family: monospace; font-size: 13px;"
        )
        self.filter_content.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.filter_content.setWordWrap(True)

        self.filter_panel = QScrollArea(self)
        self.filter_panel.setWidget(self.filter_content)
        self.filter_panel.setWidgetResizable(True)
        self.filter_panel.setStyleSheet("QScrollArea { background-color: rgba(0, 0, 0, 200); border: none; }")
        self.filter_panel.viewport().setStyleSheet("background: transparent;")
        self.filter_panel.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # never steal keyboard focus from the window itself
        self.filter_panel.hide()

        self.filter_badge = QLabel(self)
        self.filter_badge.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 10px 18px; font-size: 14px; font-weight: bold; border-radius: 6px;"
        )
        self.filter_badge.hide()

        self.fade_anim = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.fade_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.timer_paused = False
        self._pending_entry: PhotoEntry | None = None
        self._fade_phase: str | None = None
        self.fade_anim.finished.connect(self._on_fade_finished)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_photo)
        self.timer.start(self.interval_ms)

        self.schedule_timer = QTimer(self)
        self.schedule_timer.timeout.connect(self._check_active_hours)
        self.schedule_timer.start(60_000)
        self._check_active_hours()

        self.showFullScreen()
        self.setFocus()
        self._advance(self.playlist.next(), animate=False)

    # -- navigation -----------------------------------------------------

    def next_photo(self):
        if self.hist_pos < len(self.history) - 1:
            self.hist_pos += 1
            entry = self.history[self.hist_pos]
        else:
            entry = self.playlist.next()
            self.history.append(entry)
            self.hist_pos = len(self.history) - 1
        self._advance(entry, animate=True)
        self._update_timer_state()

    def previous_photo(self):
        if self.hist_pos <= 0:
            return
        self.hist_pos -= 1
        self._advance(self.history[self.hist_pos], animate=True)
        self._update_timer_state()

    def toggle_pause(self):
        self.timer_paused = not self.timer_paused
        self.pause_label.setVisible(self.timer_paused)
        if self.timer_paused:
            self._position_pause_indicator()
        if self.busy_indicator.isVisible():
            self._position_busy_indicator()  # stacks below the pause badge - its visibility just changed
        self._update_timer_state()
        if self.remote_control is not None:
            self.remote_control.set_state(paused=self.timer_paused)

    def toggle_exif(self):
        self.exif_visible = not self.exif_visible
        if self.exif_visible:
            self._update_exif_panel()
            self.exif_panel.show()
            self._position_exif_panel()
        else:
            self.exif_panel.hide()
        self._update_timer_state()

    def toggle_faces(self):
        if self.inference is None:
            self._flash_face_status("Face highlighting not configured (no --inference-host)")
            return
        self.face_overlay_visible = not self.face_overlay_visible
        if self.face_overlay_visible:
            self.face_overlay.show()
            entry = getattr(self, "current_entry", None)
            if entry is not None:
                self._update_face_overlay(entry)
        else:
            self.face_overlay.hide()
            self.face_status_badge.hide()
        self._update_timer_state()

    def _update_face_overlay(self, entry: PhotoEntry):
        if entry.is_video:
            self.face_overlay.set_faces([], 0, 0, 0)
            self._show_face_status("Faces: not available for videos")
            return
        result = self.inference.lookup(entry)
        if result is None:
            self.face_overlay.set_faces([], 0, 0, 0)
            self._show_face_status("Faces: loading…")
        elif result.error and not result.faces:
            self.face_overlay.set_faces([], 0, 0, 0)
            self._show_face_status(f"Faces: unavailable ({result.error})")
        else:
            self._render_faces(entry, result.faces)

    def _render_faces(self, entry: PhotoEntry, faces: list[dict]):
        rotation = (_EXIF_ORIENTATION_ROTATION.get(entry.exif_orientation, 0) + self.rotation_by_path.get(entry.path, 0)) % 360
        self.face_overlay.set_faces(faces, entry.width or 0, entry.height or 0, rotation)
        # Kept visible the whole time 'v' mode is on (not just while loading/
        # erroring) - boxes alone aren't a reliable "is this even on?" signal
        # since a photo with zero detected faces would otherwise show nothing at all.
        self._show_face_status(f"Faces: {len(faces)} found" if faces else "Faces: none found")

    def _show_face_status(self, text: str):
        self.face_status_badge.setText(text)
        self.face_status_badge.adjustSize()
        self._position_face_status()
        self.face_status_badge.show()

    def _flash_face_status(self, text: str):
        self._show_face_status(text)
        QTimer.singleShot(3000, self.face_status_badge.hide)

    def toggle_cast(self):
        if self.cast_session is None:
            self._flash_cast_badge(
                "Casting not available"
                if not HAVE_PYCHROMECAST
                else "Casting not configured (no --chromecast-name)"
            )
            return
        self.casting = not self.casting
        if self.remote_control is not None:
            self.remote_control.set_state(casting=self.casting)
        if self.casting:
            self.cast_session.start(self.chromecast_name)
            entry = getattr(self, "current_entry", None)
            if entry is not None:
                self._push_to_cast(entry)
            self._show_remote_qr()
        else:
            self.cast_session.stop()
            self._hide_remote_qr()

    def _show_remote_qr(self):
        if self.remote_control is None:
            return
        qr_img = qrcode.make(self.remote_control.build_url()).convert("RGB")
        pixmap = pil_to_qpixmap(qr_img).scaled(
            140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.remote_qr_label.setPixmap(pixmap)
        self.remote_qr_label.adjustSize()
        self.remote_qr_label.show()
        self.remote_qr_caption.show()
        self._position_remote_qr()

    def _hide_remote_qr(self):
        self.remote_qr_label.hide()
        self.remote_qr_caption.hide()

    def toggle_web_qr(self):
        """Shows/hides a QR code linking to the independent web viewer -
        a separate process/service (web_main.py), not something this
        window starts or knows the state of, so there's nothing here to
        check for availability like _show_remote_qr does."""
        self.web_qr_visible = not self.web_qr_visible
        if self.web_qr_visible:
            qr_img = qrcode.make(f"http://{local_ip()}:{self.web_viewer_port}/").convert("RGB")
            pixmap = pil_to_qpixmap(qr_img).scaled(
                140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.web_qr_label.setPixmap(pixmap)
            self.web_qr_label.adjustSize()
            self.web_qr_label.show()
            self.web_qr_caption.show()
            self._position_web_qr()
        else:
            self.web_qr_label.hide()
            self.web_qr_caption.hide()

    def toggle_recent(self):
        """Filters down to the self.recent_count most-recently-taken
        photos (see apply_filter's "recent" branch) - a quick way to catch
        up on whatever's been added lately without waiting for the shuffle
        to get there on its own. Pressing the key again (while already
        showing recent photos) clears back to the full library, same as
        picking "All photos" in the filter picker would."""
        if self.active_filter and any(s.kind == "recent" for s in self.active_filter):
            self._clear_filter()
        else:
            self.apply_filter([Suggestion(label="Recent", kind="recent", count=0)])

    def _on_remote_command(self, action: str):
        {
            "next": self.next_photo,
            "prev": self.previous_photo,
            "pause": self.toggle_pause,
            "rotate": self.rotate_current,
            "cast": self.toggle_cast,
            "quit": self.close,
        }[action]()

    def _on_cast_status(self, status: str):
        self.cast_badge.setText(status)
        self._position_cast_badge()
        self.cast_badge.show()
        if status == "Casting stopped":
            self.cast_badge.hide()
        self._position_remote_qr()  # the badge's size just changed (different status text), and the QR stacks beneath it

    def _flash_cast_badge(self, text: str):
        self.cast_badge.setText(text)
        self._position_cast_badge()
        self.cast_badge.show()
        QTimer.singleShot(3000, self.cast_badge.hide)

    def _push_to_cast(self, entry: PhotoEntry):
        if self.cast_session is None or not self.casting:
            return
        parts = [self._caption_place_for(entry), self._date_for(entry), self.description_by_path.get(entry.path)]
        caption = "  ·  ".join(p for p in parts if p)  # rendered onto the image as a single line
        rotation = self.rotation_by_path.get(entry.path, 0)
        try:
            image_bytes = render_captioned_image(entry, caption, rotation, resize_client=self.resize_client)
        except Exception:
            # Only reachable in remote-library mode with the resize service
            # unreachable - there's no local file left to fall back to.
            image_bytes = render_error_placeholder("Photo unavailable - resize service unreachable")
        self.cast_session.push(image_bytes)

    def toggle_help(self):
        self.help_visible = not self.help_visible
        self.help_label.setVisible(self.help_visible)
        if self.help_visible:
            self._position_help()
        self._update_timer_state()

    # -- keyword filter -----------------------------------------------------

    def toggle_filter_picker(self):
        if self.filter_picker_visible:
            self._close_filter_picker()
            return
        if self.classify is None and not self.has_locations:
            self._flash_filter_badge("Category filter not configured (no --inference-host, no GPS data)")
            return
        self._open_filter_picker("all")

    def toggle_place_picker(self):
        """'l': same picker as 'f', but listing only the places service's
        hills and protected areas (see places.py) - kept off the 'f' list,
        which is already long enough with every scene/object/face/town."""
        if self.filter_picker_visible:
            self._close_filter_picker()
            return
        if self.places is None:
            self._flash_filter_badge("Place filter not configured (no --places-host)")
            return
        if self.places.sweep_failed():
            self.places.start_sweep(self.all_entries)  # retry a sweep the service was down for
        self._rebuild_place_suggestions()
        self._open_filter_picker("places")

    def _open_filter_picker(self, mode: str):
        self._filter_picker_mode = mode
        self.filter_picker_visible = True
        if mode == "all" and self.classify is not None:
            self.classify.ensure_categories_loading()  # cheap no-op if already loaded/pending; retries after a prior failure
        self._rebuild_filter_suggestions()
        self._filter_selected = {(s.label, s.kind) for s in (self.active_filter or [])}
        self._filter_cursor = self._initial_filter_cursor()
        self._render_filter_picker()
        self.filter_panel.show()
        self._position_filter_panel()
        self._update_timer_state()

    def _close_filter_picker(self):
        self.filter_picker_visible = False
        self.filter_panel.hide()
        self._update_timer_state()

    def _rebuild_filter_suggestions(self):
        """Merges the classify service's scene/object/face categories with
        already-resolved location names into one list, sorted
        alphabetically by display text. Locations are never fetched
        eagerly - they only reflect whatever the Geocoder has already
        resolved (from captions shown during normal browsing, persisted
        permanently across restarts), so this list grows organically over
        a long-running session instead of up front blocking on thousands
        of rate-limited Nominatim lookups. Manually-entered locations ('e')
        are always included, replacing the geocoded name for that photo."""
        location_counts: dict[str, int] = {}
        for entry in self.all_entries:
            place = self._place_for(entry, resolve=False)
            if place and place != "Unknown location":
                location_counts[place] = location_counts.get(place, 0) + 1

        merged = list(self.classify.cached_categories() or []) if self.classify is not None else []
        merged += [Suggestion(label=name, kind="location", count=count) for name, count in location_counts.items()]
        merged.sort(key=lambda s: s.display.casefold())
        self._filter_suggestions = merged
        self._push_filter_words_to_remote()

    def _rebuild_place_suggestions(self):
        """Counts photos per hill/area from whatever the places service has
        already resolved - areas first (fewer, broader), then hills, each
        alphabetical. Entries with a manually-entered location still count:
        their GPS (which is what this is keyed on) is still right."""
        if self.places is None:
            return
        counts: dict[tuple[str, str], int] = {}
        for entry in self.all_entries:
            if entry.lat is None or entry.lon is None:
                continue
            for label_kind in place_labels(self.places.cached(entry.lat, entry.lon)):
                counts[label_kind] = counts.get(label_kind, 0) + 1
        suggestions = [Suggestion(label=label, kind=kind, count=count) for (label, kind), count in counts.items()]
        suggestions.sort(key=lambda s: (s.kind != "area", s.label.casefold()))
        self._place_suggestions = suggestions

    def _on_place_suggestions_stale(self):
        self._rebuild_place_suggestions()
        self._push_filter_words_to_remote()
        if self.filter_picker_visible and self._filter_picker_mode == "places":
            self._render_filter_picker()

    def _push_filter_words_to_remote(self):
        if self.remote_control is not None:
            self.remote_control.set_words([
                {"label": s.label, "kind": s.kind, "count": s.count, "display": s.display}
                for s in (*self._filter_suggestions, *self._place_suggestions)
            ])

    def _current_filter_options(self) -> list[Suggestion | None]:
        suggestions = self._place_suggestions if self._filter_picker_mode == "places" else self._filter_suggestions
        return [None, *suggestions]  # None = pinned "All photos" / clear-filter entry, always index 0

    def _initial_filter_cursor(self) -> int:
        options = self._current_filter_options()
        for i, opt in enumerate(options):
            if opt is not None and (opt.label, opt.kind) in self._filter_selected:
                return i
        return 0

    def _move_filter_cursor(self, delta: int):
        options = self._current_filter_options()
        self._filter_cursor = max(0, min(self._filter_cursor + delta, len(options) - 1))
        self._render_filter_picker()

    def _toggle_filter_selection(self):
        """Space: check/uncheck the highlighted suggestion, for selecting
        several at once (applied as their union - see apply_filter).
        Toggling the pinned "All photos" row instead clears every
        checkbox, since it's not itself a filterable item."""
        opt = self._current_filter_options()[self._filter_cursor]
        if opt is None:
            self._filter_selected.clear()
        else:
            key = (opt.label, opt.kind)
            if key in self._filter_selected:
                self._filter_selected.discard(key)
            else:
                self._filter_selected.add(key)
        self._render_filter_picker()

    def _render_filter_picker(self):
        """Renders one page of FILTER_PAGE_ROWS entries at a time - with
        400+ scene/object/face/location suggestions, rendering (and
        scrolling through) the whole list as one giant block ran off the
        screen. The visible page jumps by a full FILTER_PAGE_ROWS block
        whenever the cursor crosses its edge, rather than scrolling
        continuously, so Up/Down/PgUp/PgDn always land on a fully-rendered
        page instead of a partial one."""
        options = self._current_filter_options()
        self._filter_cursor = max(0, min(self._filter_cursor, len(options) - 1))
        page_start = (self._filter_cursor // FILTER_PAGE_ROWS) * FILTER_PAGE_ROWS
        page_end = min(page_start + FILTER_PAGE_ROWS, len(options))

        rows = []
        if page_start > 0:
            rows.append('<div style="opacity:0.5;">▲ more above (PgUp)</div>')
        for i in range(page_start, page_end):
            opt = options[i]
            if opt is None:
                text = "All photos (clear selection)"
            else:
                checked = "☑" if (opt.label, opt.kind) in self._filter_selected else "☐"
                text = f"{checked} {html.escape(opt.display)}  ({opt.count})"
            style = ' style="background:#3a6ea5;"' if i == self._filter_cursor else ""
            rows.append(f"<div{style}>{text}</div>")
        if page_end < len(options):
            rows.append('<div style="opacity:0.5;">▼ more below (PgDn)</div>')
        if len(options) == 1:  # nothing but the pinned "All photos" entry - explain why
            if self._filter_picker_mode == "places":
                if self.places is not None and self.places.sweep_failed():
                    rows.append('<div style="opacity:0.6;">Couldn\'t reach the places service - press l again to retry.</div>')
                elif self.places is not None and self.places.is_sweeping():
                    rows.append('<div style="opacity:0.6;">Still looking up places across the library — check back shortly.</div>')
                else:
                    rows.append('<div style="opacity:0.6;">No photos taken near a known hill or protected area.</div>')
            elif self._categories_error:
                rows.append(f'<div style="opacity:0.6;">Couldn\'t load categories: {html.escape(self._categories_error)}</div>')
            else:
                rows.append('<div style="opacity:0.6;">Still building the suggestion list — check back shortly.</div>')
        self.filter_content.setText("".join(rows))
        self.filter_panel.verticalScrollBar().setValue(0)  # each page starts scrolled to its own top

    def _apply_filter_picker_selection(self):
        options = self._current_filter_options()
        highlighted = options[self._filter_cursor]
        if highlighted is None:
            # "All photos" is an action, not a checkbox - Enter here always
            # clears, even if other entries are checked (so re-opening an
            # active filter and arrowing up to "All photos" still works as
            # a quick clear, without first having to uncheck everything).
            chosen = []
        elif self._filter_selected:
            chosen = [s for s in options if s is not None and (s.label, s.kind) in self._filter_selected]
        else:
            # Nothing checked - fall back to whatever's highlighted, so a plain
            # arrow-down-then-Enter still works without needing Space first.
            chosen = [highlighted]
        self._filter_selected.clear()
        self._close_filter_picker()
        self.apply_filter(chosen)

    def apply_filter(self, suggestions: list[Suggestion]):
        """Filters the slideshow to photos matching ANY of `suggestions`
        (their union) - an empty list clears back to the full library.
        Union rather than intersection: this list mixes label types (scene,
        object, face, location), and same-type combinations like "beach" +
        "mountain" would almost always intersect to nothing, since a photo
        is normally classified as one scene."""
        if not suggestions:
            self._clear_filter()
            return
        self._pending_filter_keys.clear()  # invalidate any previous in-flight apply
        needs_classify = any(s.kind not in ("location", "recent", "hill", "area") for s in suggestions)
        if needs_classify and self.classify is None:
            self._flash_filter_badge("Category filter not configured (no --inference-host)")
            return

        self._active_filter_request = suggestions
        self._filter_match_paths = set()
        for s in suggestions:
            if s.kind == "location":
                # Fully local: locations are only ever suggested once already
                # resolved (see _rebuild_filter_suggestions), so there's no
                # network round-trip needed - no classify service involved.
                self._filter_match_paths |= {
                    e.path for e in self.all_entries if self._place_for(e, resolve=False) == s.label
                }
                continue
            if s.kind in ("hill", "area"):
                # Also fully local - only ever suggested once the places
                # service has resolved them (see _rebuild_place_suggestions).
                self._filter_match_paths |= {e.path for e in self._entries_at_place(s.label, s.kind)}
                continue
            if s.kind == "recent":
                # Also fully local - sorted by taken_ts (which is already
                # mtime-backfilled for anything with no real EXIF/Takeout
                # date, same as everywhere else this field is used), not
                # file mtime directly, so this means "recently taken", not
                # "recently scanned/copied into the library".
                recent = sorted(
                    (e for e in self.all_entries if e.taken_ts is not None),
                    key=lambda e: e.taken_ts, reverse=True,
                )[: self.recent_count]
                self._filter_match_paths |= {e.path for e in recent}
                continue
            cached = self.classify.lookup_filter(s.label)
            if cached is not None:
                self._filter_match_paths |= {
                    self._entries_by_relative_path[p].path for p in cached if p in self._entries_by_relative_path
                }
            else:
                self._pending_filter_keys.add(s.label)

        if self._pending_filter_keys:
            # Persistent, not a timed flash: popular categories can take tens of
            # seconds to paginate (e.g. ~55k matches took ~28s in practice), and a
            # fixed-duration flash would vanish long before the fetch resolves,
            # making it look broken. _on_filter_resolved/_on_filter_failed replace
            # this text once every pending label has resolved.
            names = "”, “".join(s.display for s in suggestions if s.label in self._pending_filter_keys)
            self._show_filter_status(f"Loading “{names}”…")
        else:
            self._finish_apply_filter(suggestions, self._filter_match_paths)

    def _finish_apply_filter(self, suggestions: list[Suggestion], matching_paths: set[str]):
        matches = [e for e in self.all_entries if e.path in matching_paths]
        names = "”, “".join(s.display for s in suggestions)
        if not matches:
            self._flash_filter_badge(f"No photos found for “{names}”")
            return
        self.active_filter = suggestions
        self._active_filter_count = len(matches)
        self.playlist = Playlist(matches)
        self._update_filter_badge()
        if self.remote_control is not None:
            self.remote_control.set_state(active_filter=f"“{names}”", active_filter_count=len(matches))
        self.next_photo()

    def _clear_filter(self):
        was_pending = bool(self._pending_filter_keys)
        self._pending_filter_keys.clear()  # invalidate any in-flight apply so it can't re-apply after a clear
        if not self.active_filter:
            if was_pending:
                self._update_filter_badge()  # clears a "Loading…" status left over from the cancelled fetch
            return
        self.active_filter = None
        self.playlist = Playlist(self.all_entries)
        self._update_filter_badge()
        if self.remote_control is not None:
            self.remote_control.set_state(active_filter=None, active_filter_count=None)
        self.next_photo()

    def _on_categories_loaded(self, suggestions: list[Suggestion]):
        self._categories_error = None
        self._rebuild_filter_suggestions()
        if self.filter_picker_visible:
            self._filter_cursor = self._initial_filter_cursor()
            self._render_filter_picker()

    def _on_categories_failed(self, message: str):
        self._categories_error = message
        if self.filter_picker_visible:
            self._render_filter_picker()

    def _on_location_resolved(self, key: str, place_name: str):
        """Fires on every geocode resolution, including ones triggered
        purely by caption display (not the filter picker) - the location
        suggestion list grows opportunistically as the slideshow naturally
        visits new places, with no dedicated bulk-resolve step."""
        self._rebuild_filter_suggestions()
        if self.filter_picker_visible:
            self._render_filter_picker()

    def _on_filter_resolved(self, label: str, relative_paths):
        if label not in self._pending_filter_keys:
            return  # superseded by a newer apply or a clear - discard, like _on_inference_resolved's path check
        self._pending_filter_keys.discard(label)
        self._filter_match_paths |= {
            self._entries_by_relative_path[p].path for p in relative_paths if p in self._entries_by_relative_path
        }
        if not self._pending_filter_keys:
            self._finish_apply_filter(self._active_filter_request, self._filter_match_paths)

    def _on_filter_failed(self, label: str, message: str):
        if label not in self._pending_filter_keys:
            return
        self._pending_filter_keys.clear()  # abort the whole multi-select apply, not just this one label
        self._flash_filter_badge(f"Couldn't load “{label}”: {message}")

    def _entries_at_place(self, label: str, kind: str) -> list[PhotoEntry]:
        if self.places is None:
            return []
        return [
            e for e in self.all_entries
            if e.lat is not None and e.lon is not None
            and (label, kind) in place_labels(self.places.cached(e.lat, e.lon))
        ]

    def _find_suggestion(self, display: str) -> Suggestion | None:
        # Matched against .display, not .label: that's what the remote control's
        # word datalist actually shows/sends (e.g. "Steve (face)", not "Steve").
        return next((s for s in (*self._filter_suggestions, *self._place_suggestions) if s.display == display), None)

    def _on_remote_filter_selected(self, word: str):
        word = word.strip()
        if not word:
            self.apply_filter([])
            return
        labels = [w.strip() for w in word.split(",") if w.strip()]
        chosen = [self._find_suggestion(w) or Suggestion(label=w, kind="?", count=0) for w in labels]
        self.apply_filter(chosen)

    def _update_filter_badge(self):
        if not self.active_filter:
            self.filter_badge.hide()
        else:
            names = ", ".join(s.display for s in self.active_filter)
            self.filter_badge.setText(f"Filtered: {names} · {self._active_filter_count} photos  (f/l to change)")
            self.filter_badge.show()
        self._position_filter_badge()

    def _flash_filter_badge(self, text: str):
        self._show_filter_status(text)
        QTimer.singleShot(3000, self._update_filter_badge)  # reverts to the persistent state (hidden or active-filter text)

    def _show_filter_status(self, text: str):
        self.filter_badge.setText(text)
        self.filter_badge.show()
        self._position_filter_badge()

    # -- scheduling -------------------------------------------------------

    def _timer_should_run(self) -> bool:
        return (
            not self.timer_paused and not self.blanked and not self.exif_visible and not self.help_visible
            and not self.filter_picker_visible and not self.face_overlay_visible
        )

    def _update_timer_state(self):
        """(Re)starts the countdown if nothing is holding it back, else
        stops it. QTimer.start() on an already-running timer just resets
        its countdown, which is exactly what manual next/prev navigation
        wants too, so this single method covers both cases. Keeps an
        in-progress video burst's playback paused/resumed in lockstep,
        so pausing, active-hours blanking, and every overlay freeze a
        live burst exactly like they already freeze the countdown."""
        if self._timer_should_run():
            self.timer.start(self._current_interval_ms)
            if self._bursting:
                self.video_player.play()
        else:
            self.timer.stop()
            if self._bursting:
                self.video_player.pause()

    def _check_active_hours(self):
        if self.active_hours is None:
            return
        start, end = self.active_hours
        now = datetime.now().time()
        active = (start <= now <= end) if start <= end else (now >= start or now <= end)
        if active == (not self.blanked):
            return
        self.blanked = not active
        self.blank_overlay.setVisible(self.blanked)
        if self.blanked:
            self.blank_overlay.raise_()
        self._update_timer_state()

    # -- display ----------------------------------------------------------

    def _advance(self, entry: PhotoEntry, animate: bool):
        self._stop_video_burst()
        self.current_entry = entry
        if not self.history or self.history[self.hist_pos] is not entry:
            self.history.append(entry)
            self.hist_pos = len(self.history) - 1

        if animate and self.fade_ms > 0:
            self._pending_entry = entry
            self.fade_anim.stop()
            self._fade_phase = "out"
            self.fade_anim.setDuration(self.fade_ms // 2)
            self.fade_anim.setStartValue(self.opacity_effect.opacity())
            self.fade_anim.setEndValue(0.0)
            self.fade_anim.start()
        else:
            self._show_entry(entry)
            self.opacity_effect.setOpacity(1.0)

        self._preload(self.playlist.peek_next())

    def _on_fade_finished(self):
        if self._fade_phase == "out":
            entry, self._pending_entry = self._pending_entry, None
            if entry is not None:
                self._show_entry(entry)
            self._fade_phase = "in"
            self.fade_anim.setDuration(self.fade_ms // 2)
            self.fade_anim.setStartValue(0.0)
            self.fade_anim.setEndValue(1.0)
            self.fade_anim.start()
        elif self._fade_phase == "in":
            self._fade_phase = None

    def _show_entry(self, entry: PhotoEntry):
        display_path = _display_path(entry)
        pixmap = self._pixmap_cache.get(display_path)
        if pixmap is None:
            if display_path in self._inflight_preloads:
                # Already being decoded in the background (scheduled as an
                # earlier "next photo" preload) - don't redundantly decode
                # it again here. _on_preloaded() applies the real pixmap
                # once that finishes, as long as this is still the entry on
                # screen at that point; without that, navigating here before
                # the preload finished would show "could not load image"
                # permanently; it'd only self-correct if you navigated away
                # and back, which just gives the preload time to finish.
                self._show_loading_placeholder()
            else:
                pixmap = load_pixmap(display_path, entry, self.resize_client)
                self._pixmap_cache[display_path] = pixmap
                self._apply_pixmap(pixmap)
        else:
            self._apply_pixmap(pixmap)
        self._update_caption(entry)
        self.video_badge.setVisible(entry.is_video)
        if entry.is_video:
            self._position_video_badge()
        self._position_web_qr()  # the video badge it stacks above may have just appeared/disappeared
        if self.exif_visible:
            self._update_exif_panel()
        if self.face_overlay_visible:
            self._update_face_overlay(entry)
        if self.casting:
            self._push_to_cast(entry)
        if self.orientation is not None:
            self._maybe_guess_orientation(entry)

        if self._video_burst_eligible(entry):
            # Debounced (see VIDEO_BURST_DEBOUNCE_MS) - don't touch the video
            # player yet. self.interval_ms applies provisionally until (and
            # unless) _maybe_start_video_burst actually starts a burst.
            QTimer.singleShot(VIDEO_BURST_DEBOUNCE_MS, lambda e=entry: self._maybe_start_video_burst(e))
        self._current_interval_ms = self.interval_ms
        self._update_timer_state()

    def _maybe_start_video_burst(self, entry: PhotoEntry):
        if self.current_entry is not entry:
            return  # navigated away before settling here - never touched the video player at all
        self._start_video_burst(entry)
        self._update_timer_state()

    def _show_loading_placeholder(self):
        self.image_label.setText("Loading…")
        self.image_label.setStyleSheet("color: gray; font-size: 20px;")

    def _apply_pixmap(self, pixmap: QPixmap | None):
        if pixmap is None:
            self.image_label.setText("(could not load image)")
            self.image_label.setStyleSheet("color: gray; font-size: 20px;")
            return
        current = getattr(self, "current_entry", None)
        rotation = 0
        if current is not None:
            rotation = (
                _EXIF_ORIENTATION_ROTATION.get(current.exif_orientation, 0)
                + self.rotation_by_path.get(current.path, 0)
            ) % 360
        if rotation:
            pixmap = pixmap.transformed(QTransform().rotate(rotation))
        scaled = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)
        self._position_face_overlay()

    # -- video bursts -------------------------------------------------------

    def _video_burst_eligible(self, entry: PhotoEntry) -> bool:
        if not self.video_burst_enabled or not entry.is_video:
            return False
        if not entry.duration_seconds or entry.duration_seconds < 1.0:
            return False
        if self._video_exclude_categories:
            if self.classify is None:
                return False  # shouldn't happen after main.py's guard, defensive
            exclusions = self.classify.cached_video_exclusions()
            if exclusions is None:
                return False  # still loading -> fail closed
            rel = self._relative_path_by_path.get(entry.path)
            if rel is not None and rel in exclusions:
                return False
        return True

    def _ensure_video_player(self):
        """Imports Qt Multimedia and constructs the player on first actual
        use, not at module load time - most runs of this window never play
        a single video, so there's no reason to load a whole extra Qt
        module (and whatever native backend it probes for) for every
        instance."""
        if self.video_player is None:
            from PySide6.QtMultimedia import QMediaPlayer, QVideoSink

            self.video_player = QMediaPlayer(self)
            self.video_sink = QVideoSink(self)
            self.video_player.setVideoSink(self.video_sink)
            self.video_sink.videoFrameChanged.connect(self._on_video_frame)
        return self.video_player

    def _start_video_burst(self, entry: PhotoEntry):
        self._ensure_video_player()
        duration = entry.duration_seconds
        window = min(self.video_burst_ms / 1000, duration)
        start = random.uniform(0, max(0.0, duration - window))
        self.video_player.setSource(QUrl.fromLocalFile(entry.path))
        self.video_player.setPosition(int(start * 1000))
        self._bursting = True
        self._current_interval_ms = int(window * 1000)
        # Playback itself is (re)started by the _update_timer_state() call
        # that always immediately follows this, which is also what pauses/
        # resumes it in lockstep with the countdown timer thereafter -
        # calling .play() here too would just be a redundant extra call.

    def _stop_video_burst(self):
        if self._bursting:
            self.video_player.stop()
            self._bursting = False

    def _on_video_frame(self, frame):
        if not self._bursting or not frame.isValid():
            return
        image = frame.toImage()
        if not image.isNull():
            self._apply_pixmap(QPixmap.fromImage(image))

    def rotate_current(self):
        entry = getattr(self, "current_entry", None)
        if entry is None:
            return
        self.rotation_by_path[entry.path] = (self.rotation_by_path.get(entry.path, 0) + 90) % 360
        self._save_prefs(entry.path, rotation_degrees=self.rotation_by_path[entry.path])
        self._apply_pixmap(self._pixmap_cache.get(_display_path(entry)))
        if self.face_overlay_visible and not entry.is_video and self.inference is not None:
            result = self.inference.lookup(entry)
            if result is not None:
                self._render_faces(entry, result.faces)
        if self.casting:
            self._push_to_cast(entry)

    def _save_prefs(self, path: str, **fields):
        """Persists a change to one photo's preferences - `fields` is any
        subset of rotation_degrees/hidden/oriented/location/description/date, matching
        prefs_client.PrefsClient.patch's partial-update contract. With a
        prefs service configured, only that one field set is sent (a
        cheap, fire-and-forget PATCH); otherwise falls back to rewriting
        the whole local cache file from the current in-memory state (the
        original, pre-service posture - `fields` is unused in that case,
        since the file has no notion of a partial update)."""
        if self.prefs_client is not None:
            self.prefs_client.patch(path, **fields)
        elif self.prefs_path is not None:
            save_prefs(
                self.prefs_path, self.rotation_by_path, self.hidden_paths, self.oriented_paths,
                self.location_by_path, self.description_by_path, self.date_by_path,
            )

    def _maybe_guess_orientation(self, entry: PhotoEntry):
        """Kicks off a background orientation guess (see orientation.py) the
        first time a photo with no usable EXIF orientation is shown - videos
        and any photo whose EXIF orientation tag says otherwise are never
        second-guessed, only ever this "we genuinely don't know" case (see
        indexer.exif_orientation - a missing tag and an explicit "1, already
        upright" tag are indistinguishable, so this also fires harmlessly
        for already-correct photos; the guess is simply discarded if it
        doesn't clear orientation_min_confidence). Already-asked photos
        (this run or a past one, tracked in `oriented_paths`) and anything
        the user has already manually rotated (`rotation_by_path`) are
        never re-asked, the latter so a pending guess can't clobber a
        rotation the user already picked - see _on_orientation_resolved."""
        if entry.is_video or entry.exif_orientation != 1:
            return
        if entry.path in self.oriented_paths or entry.path in self.rotation_by_path:
            return
        self.orientation.request(entry)

    def _on_orientation_resolved(self, path: str, result: OrientationResult):
        """Fires for both this service's callers: _maybe_guess_orientation's
        real auto-apply request, and _orientation_lines' diagnostic lookup
        for the 'i' overlay (which asks about photos with perfectly good
        EXIF orientation too, purely so the guess can be eyeballed against
        a known-correct answer) - so a guess is only ever actually applied
        (and only ever recorded in the persisted `oriented_paths`, which
        _maybe_guess_orientation's own "already asked" check relies on)
        when the entry itself is still one _maybe_guess_orientation would
        have asked about in the first place."""
        entry = self._entry_by_path.get(path)
        applied = False
        if entry is not None and entry.exif_orientation == 1:
            self.oriented_paths.add(path)
            fields = {"oriented": True}
            if (
                not result.error
                and result.rotation_degrees
                and result.confidence >= self.orientation_min_confidence
                and path not in self.rotation_by_path  # a manual 'r' press while this was in flight wins
            ):
                self.rotation_by_path[path] = result.rotation_degrees
                fields["rotation_degrees"] = result.rotation_degrees
                applied = True
            self._save_prefs(path, **fields)

        current = getattr(self, "current_entry", None)
        if current is not None and current.path == path:
            if applied:
                self._apply_pixmap(self._pixmap_cache.get(_display_path(current)))
                if self.casting:
                    self._push_to_cast(current)
            if self.exif_visible:
                self._update_exif_panel()

    def hide_current(self):
        """'x': permanently excludes the current photo from the slideshow -
        removed from this run immediately and never loaded again on future
        runs (see prefs_path/load_prefs in main.py)."""
        entry = getattr(self, "current_entry", None)
        if entry is None:
            return
        self.hidden_paths.add(entry.path)
        self.rotation_by_path.pop(entry.path, None)
        self.oriented_paths.discard(entry.path)
        # Only forgotten for this run (so they drop out of the filter
        # picker) - deliberately not cleared on the prefs service, so
        # un-hiding a photo there brings its location/description back too.
        self.location_by_path.pop(entry.path, None)
        self.description_by_path.pop(entry.path, None)
        self.date_by_path.pop(entry.path, None)
        self._save_prefs(entry.path, hidden=True, rotation_degrees=None, oriented=False)
        # Whatever was ahead of `entry` in forward (redo) history shifts down
        # into its slot once `entry` is removed below - remembered here so we
        # can tell "just show what's now sitting at hist_pos" (redo history
        # existed) apart from "pull a fresh one from the playlist" (entry was
        # the live edge), rather than always advancing and silently skipping
        # whatever photo was next in line.
        had_forward_history = self.hist_pos < len(self.history) - 1
        self._remove_entry(entry)
        if not self.all_entries:
            self.current_entry = None
            self.image_label.setText("No photos left - all hidden")
            self.image_label.setStyleSheet("color: gray; font-size: 20px;")
            self.caption_label.setText("")
            self.timer.stop()
            return
        if had_forward_history and self.history:
            self._advance(self.history[self.hist_pos], animate=True)
            self._update_timer_state()
        else:
            self.next_photo()

    def edit_details(self):
        """'e': lets the user type a location, description and/or date for
        the current photo - the location replaces the GPS place name wherever
        the caption is shown (here, when casting, in the web viewer, and in
        the 'f' picker), the date replaces the photo's own date in the
        caption, and the description is shown beneath it. Saved to the
        prefs service (or the local photo-prefs.json) like 'r'/'x'; blanking
        a field clears it."""
        entry = getattr(self, "current_entry", None)
        if entry is None or self.filter_picker_visible:
            return
        self.timer.stop()
        result = self._ask_details(entry)
        if result is not None:
            self._set_details(entry, *result)
        self._update_timer_state()
        self.setFocus()  # the modal dialog just had it - see _confirm_quit

    def _ask_details(self, entry: PhotoEntry) -> tuple[str, str, str | None] | None:
        """The modal entry dialog - split out of edit_details so tests can
        stub it. Returns (location, description, date) - the date already
        parsed into the service's ISO form, None if blank - or None if
        cancelled. Save is refused while the date doesn't parse."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Photo details")
        dialog.setMinimumWidth(600)
        dialog.setStyleSheet(
            DIALOG_STYLESHEET
            + "QLabel#dateHint { color: #aaa; font-size: 14px; }"
            "QLabel#dateHint[error=\"true\"] { color: #ff6b6b; }"
        )
        form = QFormLayout(dialog)
        location_edit = QLineEdit(self.location_by_path.get(entry.path, ""))
        location_edit.setMaxLength(DETAILS_MAX_LENGTH)
        geocoded = self.geocoder.cached_place(entry.lat, entry.lon) if entry.lat is not None and entry.lon is not None else None
        location_edit.setPlaceholderText(geocoded or "e.g. Grandma's garden, Leeds")
        description_edit = QLineEdit(self.description_by_path.get(entry.path, ""))
        description_edit.setMaxLength(DETAILS_MAX_LENGTH)
        entered_date = self.date_by_path.get(entry.path)
        date_edit = QLineEdit(partial_date_to_input(entered_date) if entered_date else "")
        date_edit.setPlaceholderText(
            entry.taken_dt.strftime("%d-%m-%Y") if entry.taken_dt else "e.g. 25-12-1982, 12-1982, nov 82, 1982"
        )
        date_hint = QLabel()
        date_hint.setObjectName("dateHint")
        form.addRow("Location:", location_edit)
        form.addRow("Description:", description_edit)
        form.addRow("Date:", date_edit)
        form.addRow("", date_hint)

        def update_date_hint() -> bool:
            try:
                parsed = parse_partial_date(date_edit.text())
            except ValueError:
                date_hint.setText("Not a date I recognise - try 25-12-1982, 12-1982, nov 82 or 1982")
                ok = False
            else:
                if parsed is not None:
                    date_hint.setText(f"→ {format_partial_date(parsed)}")
                elif entered_date:
                    date_hint.setText("Clears the entered date")
                else:
                    date_hint.setText("Leave blank to use the photo's own date")
                ok = True
            date_hint.setProperty("error", not ok)
            date_hint.style().unpolish(date_hint)  # re-apply the [error] stylesheet selector
            date_hint.style().polish(date_hint)
            return ok

        def accept_if_valid():
            if update_date_hint():
                dialog.accept()

        date_edit.textChanged.connect(update_date_hint)
        update_date_hint()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(accept_if_valid)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return location_edit.text(), description_edit.text(), parse_partial_date(date_edit.text())

    def _set_details(self, entry: PhotoEntry, location: str, description: str, date: str | None):
        """`date` is already in the service's ISO form (see _ask_details)."""
        fields = {}
        for value, store, field in (
            (location.strip(), self.location_by_path, "location"),
            (description.strip(), self.description_by_path, "description"),
            (date or "", self.date_by_path, "date"),
        ):
            if value == store.get(entry.path, ""):
                continue
            if value:
                store[entry.path] = value
            else:
                store.pop(entry.path, None)
            fields[field] = value or None  # None clears it on the service, same as hide_current's rotation_degrees
        if not fields:
            return
        self._save_prefs(entry.path, **fields)
        if "location" in fields:
            self.has_locations = self.has_locations or bool(location.strip())
            self._rebuild_filter_suggestions()
        current = getattr(self, "current_entry", None)
        if current is not None and current.path == entry.path:
            self._update_caption(entry)
            if self.exif_visible:
                self._update_exif_panel()
            if self.casting:
                self._push_to_cast(entry)

    def _remove_entry(self, entry: PhotoEntry):
        """Strips `entry` out of every place it's tracked, so a hidden
        photo can't resurface via history, an active keyword filter, or a
        filter re-applied later in the same run."""
        self.all_entries = [e for e in self.all_entries if e.path != entry.path]
        self._entry_by_path.pop(entry.path, None)
        self.playlist.remove(entry)
        self.history = [e for e in self.history if e.path != entry.path]
        self.hist_pos = min(self.hist_pos, len(self.history) - 1)
        rel = self._relative_path_by_path.pop(entry.path, None)
        if rel is not None:
            self._entries_by_relative_path.pop(rel, None)
        if self.active_filter:
            self._active_filter_count = max(0, self._active_filter_count - 1)
            self._update_filter_badge()
            if self.remote_control is not None:
                names = ", ".join(s.display for s in self.active_filter)
                self.remote_control.set_state(
                    active_filter=f"“{names}”", active_filter_count=self._active_filter_count
                )

    def _place_for(self, entry: PhotoEntry, resolve: bool = True) -> str | None:
        """A manually-entered location ('e') wins over the GPS place name.
        With `resolve`, a not-yet-geocoded place is queued for lookup (and
        _on_geocode_resolved refreshes the caption later); without it, only
        an already-cached name is returned - for bulk scans like the filter
        picker, which must never trigger thousands of Nominatim requests."""
        location = self.location_by_path.get(entry.path)
        if location:
            return location
        if entry.lat is None or entry.lon is None:
            return None
        if resolve:
            return self.geocoder.lookup(entry.lat, entry.lon)
        return self.geocoder.cached_place(entry.lat, entry.lon)

    def _caption_place_for(self, entry: PhotoEntry, resolve: bool = True) -> str | None:
        """What the caption shows for a photo's location: a manually-entered
        location ('e') wins outright; otherwise the places service's hill/
        area (when there is one) ahead of the geocoded town/country, e.g.
        "Scafell Pike (978 m), Lake District · Seathwaite, United Kingdom"."""
        location = self.location_by_path.get(entry.path)
        if location:
            return location
        geocoded = self._place_for(entry, resolve)
        place = None
        if self.places is not None and entry.lat is not None and entry.lon is not None:
            info = self.places.lookup(entry.lat, entry.lon) if resolve else self.places.cached(entry.lat, entry.lon)
            place = format_place(info)
        return " · ".join(p for p in (place, geocoded) if p) or None

    def _date_for(self, entry: PhotoEntry) -> str:
        """A manually-entered date ('e') wins over the photo's own."""
        entered = self.date_by_path.get(entry.path)
        return format_partial_date(entered) if entered else _format_date(entry)

    def _update_caption(self, entry: PhotoEntry):
        parts = [p for p in (self._caption_place_for(entry), self._date_for(entry)) if p]
        lines = ["  ·  ".join(parts)] if parts else []
        description = self.description_by_path.get(entry.path)
        if description:
            lines.append(description)
        self.caption_label.setText("\n".join(lines))
        self.caption_label.adjustSize()
        self._position_caption()

    def _on_geocode_resolved(self, key: str, place_name: str):
        entry = getattr(self, "current_entry", None)
        if entry and entry.lat is not None and entry.lon is not None and cache_key(entry.lat, entry.lon) == key:
            self._update_caption(entry)
        if self.exif_visible and entry and entry.lat is not None and entry.lon is not None and cache_key(entry.lat, entry.lon) == key:
            self._update_exif_panel()

    def _on_places_resolved(self, key: str, info: dict):
        self._on_geocode_resolved(key, "")  # same current-entry refresh of the caption and 'i' panel
        if not self._place_rebuild_timer.isActive():
            self._place_rebuild_timer.start(PLACE_SUGGESTIONS_REBUILD_MS)

    def _update_exif_panel(self):
        entry = getattr(self, "current_entry", None)
        if entry is None:
            self.exif_content.setText("No photo loaded.")
            return

        lines = [
            f"File: {entry.path}",
            f"Dimensions: {entry.width} x {entry.height}" if entry.width else "Dimensions: unknown",
            f"Taken: {entry.taken_dt.isoformat() if entry.taken_dt else 'unknown'}"
            + (" (guessed from file date, not EXIF/Takeout/QuickTime)" if entry.date_is_guess else ""),
        ]
        entered_date = self.date_by_path.get(entry.path)
        if entered_date:
            lines.append(f"Date entered: {format_partial_date(entered_date)} ({entered_date})")
        if entry.lat is not None and entry.lon is not None:
            lines.append(f"GPS: {entry.lat:.6f}, {entry.lon:.6f}")
        else:
            lines.append("GPS: none")
        place = self._place_for(entry)
        if place:
            lines.append(f"Location: {place}" + (" (entered manually)" if entry.path in self.location_by_path else ""))
        if self.places is not None and entry.lat is not None and entry.lon is not None:
            described = describe_place(self.places.cached(entry.lat, entry.lon))
            if described:
                lines.append(f"Place: {described}")
        description = self.description_by_path.get(entry.path)
        if description:
            lines.append(f"Description: {description}")
        if entry.is_video:
            lines.append("Video: still frame shown, EXIF not applicable - see video metadata below")

        if self.inference is not None:
            lines.append("")
            lines.extend(self._inference_lines(entry))

        if self.orientation is not None and not entry.is_video:
            lines.append("")
            lines.extend(self._orientation_lines(entry))

        lines.append("")
        lines.append("Video metadata:" if entry.is_video else "EXIF tags:")
        exif_rows = self._get_metadata_dump(entry)
        if exif_rows:
            for name, value in sorted(exif_rows):
                lines.append(f"  {name}: {value}")
        else:
            lines.append("  (none found)")

        self.exif_content.setText("\n".join(lines))
        self._update_download_qr(entry)

    def _get_metadata_dump(self, entry: PhotoEntry) -> list[tuple[str, str]]:
        """EXIF tags (photos) or container/stream metadata (videos) for the
        'i' overlay - tries the resize service first when configured (it
        may have fast local disk access to a file this machine can only
        reach slowly, e.g. over NFS), falling back to reading the file
        directly on any failure, same posture as rendering."""
        if self.resize_client is not None:
            try:
                if entry.is_video:
                    return self.resize_client.get_video_metadata(entry)
                return self.resize_client.get_exif(entry)
            except Exception:
                pass
        return read_video_metadata_dump(entry.path) if entry.is_video else read_exif_dump(entry.path)

    def _inference_lines(self, entry: PhotoEntry) -> list[str]:
        """Scene/object/face detection lines for the EXIF overlay, from the
        LAN inference service (see inference.py). `self.inference` must be
        set - callers check that first."""
        result = self.inference.lookup(entry)
        if result is None:
            return ["Scene/objects/faces: looking up…"]
        if result.error and not (result.scenes or result.objects or result.faces):
            return [f"Scene/objects/faces: unavailable ({result.error})"]

        lines = []
        if result.scenes:
            top = ", ".join(f"{s['label']} {s['confidence'] * 100:.0f}%" for s in result.scenes[:3])
            lines.append(f"Scene: {top}")
        if result.objects:
            objs = ", ".join(f"{o['label']} {o['confidence'] * 100:.0f}%" for o in result.objects)
            lines.append(f"Objects: {objs}")
        if result.faces:
            faces = ", ".join(f"{f['name'] or 'unknown'} {f['confidence'] * 100:.0f}%" for f in result.faces)
            lines.append(f"Faces: {faces}")
        if not lines:
            lines.append("Scene/objects/faces: nothing detected")
        return lines

    def _orientation_lines(self, entry: PhotoEntry) -> list[str]:
        """Orientation-guessing service's raw result for the 'i' overlay -
        shown for every (non-video) photo, not just the ones
        _maybe_guess_orientation would ever act on, so a guess can be
        visually compared against a photo whose real orientation is
        already known from EXIF - useful for judging the model's accuracy
        before trusting --orientation-min-confidence. `self.orientation`
        must be set - callers check that first."""
        result = self.orientation.lookup(entry)
        if result is None:
            return ["Orientation guess: looking up…"]
        if result.error:
            return [f"Orientation guess: unavailable ({result.error})"]

        if entry.exif_orientation != 1:
            note = "EXIF orientation already known - shown for comparison only, never applied"
        elif not result.rotation_degrees:
            note = "already upright"
        elif result.confidence >= self.orientation_min_confidence:
            note = "applied"
        else:
            note = f"below --orientation-min-confidence ({self.orientation_min_confidence:.2f}), not applied"
        return [f"Orientation guess: {result.rotation_degrees}° CW, {result.confidence * 100:.0f}% confidence ({note})"]

    def _on_inference_resolved(self, path: str, result: InferenceResult):
        entry = getattr(self, "current_entry", None)
        if entry is None or entry.path != path:
            return  # superseded by navigation - the new entry's own lookup() call already kicked off its own fetch
        if self.exif_visible:
            self._update_exif_panel()
        if self.face_overlay_visible:
            self._update_face_overlay(entry)

    def _update_download_qr(self, entry: PhotoEntry):
        if self.download_server is None:
            self.qr_label.clear()
            self.qr_caption.clear()
            return
        token = self.download_server.issue_token(entry.path, self.download_ttl, load=self._original_loader(entry))
        url = self.download_server.build_url(token)
        qr_img = qrcode.make(url).convert("RGB")
        pixmap = pil_to_qpixmap(qr_img).scaled(
            220, 220, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        minutes = int(self.download_ttl // 60) or 1
        self.qr_label.setPixmap(pixmap)
        self.qr_caption.setText(f"Scan to download the original file.\nExpires in {minutes} min or after first use.")

    def _original_loader(self, entry: PhotoEntry):
        """The download QR's byte source: tries the resize service first
        when configured (in remote-library mode entry.path is relative to
        *its* library and doesn't exist on this machine at all), falling
        back to reading the file directly - same posture as
        _get_metadata_dump. Runs on the download server's thread when the
        link is actually used, not now."""
        resize_client = self.resize_client

        def load() -> bytes:
            if resize_client is None:
                return Path(entry.path).read_bytes()
            try:
                return resize_client.get_original(entry)
            except Exception as remote_exc:
                try:
                    return Path(entry.path).read_bytes()
                except OSError:
                    raise remote_exc from None  # the local miss is expected in remote-library mode - report the real failure

        return load

    # -- preloading ---------------------------------------------------------

    def _preload(self, entry: PhotoEntry):
        display_path = _display_path(entry)
        if display_path in self._pixmap_cache or display_path in self._inflight_preloads:
            return
        self._inflight_preloads.add(display_path)
        self.thread_pool.start(_PreloadTask(display_path, self._preload_signal, entry, self.resize_client))

    def _on_preloaded(self, path: str, pixmap: QPixmap | None):
        self._inflight_preloads.discard(path)
        self._pixmap_cache[path] = pixmap
        current = getattr(self, "current_entry", None)
        if current is not None and path == _display_path(current):
            self._apply_pixmap(pixmap)  # this finished after _show_entry already moved past it - catch up now
        if len(self._pixmap_cache) > PRELOAD_CACHE_SIZE:
            oldest = next(iter(self._pixmap_cache))
            current = getattr(self, "current_entry", None)
            if oldest != (_display_path(current) if current else None):
                del self._pixmap_cache[oldest]

    # -- Qt events ------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.image_label.setGeometry(self.rect())
        self.blank_overlay.setGeometry(self.rect())
        if self.blanked:
            self.blank_overlay.raise_()
        current = getattr(self, "current_entry", None)
        if self.image_label.pixmap() and current:
            self._apply_pixmap(self._pixmap_cache.get(_display_path(current)))
        self._position_caption()
        self._position_pause_indicator()
        self._position_busy_indicator()
        self._position_video_badge()
        self._position_face_status()
        self._position_exif_panel()
        self._position_filter_panel()
        self._position_cast_badge()
        self._position_remote_qr()
        self._position_web_qr()
        self._position_help()

    def _position_help(self):
        self.help_label.adjustSize()
        self.help_label.move((self.width() - self.help_label.width()) // 2, (self.height() - self.help_label.height()) // 2)
        self.help_label.raise_()

    def _position_caption(self):
        self.caption_label.adjustSize()
        margin = 24
        self.caption_label.move(margin, self.height() - self.caption_label.height() - margin)
        self.caption_label.raise_()

    def _position_pause_indicator(self):
        self.pause_label.adjustSize()
        margin = 24
        self.pause_label.move(self.width() - self.pause_label.width() - margin, margin)
        self.pause_label.raise_()

    def _position_busy_indicator(self):
        self.busy_indicator.adjustSize()
        margin = 24
        top = margin + (self.pause_label.height() + 8 if self.pause_label.isVisible() else 0)
        self.busy_indicator.move(self.width() - self.busy_indicator.width() - margin, top)
        self.busy_indicator.raise_()

    def _any_service_busy(self) -> bool:
        return (
            self.geocoder.is_busy()
            or (self.inference is not None and self.inference.is_busy())
            or (self.orientation is not None and self.orientation.is_busy())
            or (self.classify is not None and self.classify.is_busy())
            or (self.places is not None and self.places.is_busy())
        )

    def _tick_busy_indicator(self):
        if self._any_service_busy():
            self._busy_frame = (self._busy_frame + 1) % len(BUSY_SPINNER_FRAMES)
            self.busy_indicator.setText(BUSY_SPINNER_FRAMES[self._busy_frame])
            if not self.busy_indicator.isVisible():
                self.busy_indicator.show()
                self._position_busy_indicator()
        elif self.busy_indicator.isVisible():
            self.busy_indicator.hide()

    def _position_cast_badge(self):
        self.cast_badge.adjustSize()
        margin = 24
        self.cast_badge.move(margin, margin)
        self.cast_badge.raise_()

    def _position_remote_qr(self):
        margin = 24
        top = margin + (self.cast_badge.height() + 8 if self.cast_badge.isVisible() else 0)
        self.remote_qr_label.move(margin, top)
        self.remote_qr_label.raise_()
        self.remote_qr_caption.adjustSize()
        self.remote_qr_caption.move(margin, top + self.remote_qr_label.height() + 4)
        self._position_filter_badge()

    def _position_filter_badge(self):
        margin = 24
        top = margin + (self.cast_badge.height() + 8 if self.cast_badge.isVisible() else 0)
        if self.remote_qr_label.isVisible():
            top += self.remote_qr_label.height() + 4 + self.remote_qr_caption.height() + 8
        self.filter_badge.adjustSize()
        self.filter_badge.move(margin, top)
        self.filter_badge.raise_()
        self.remote_qr_caption.raise_()

    def _position_video_badge(self):
        self.video_badge.adjustSize()
        margin = 24
        self.video_badge.move(
            self.width() - self.video_badge.width() - margin,
            self.height() - self.video_badge.height() - margin,
        )
        self.video_badge.raise_()

    def _position_web_qr(self):
        margin = 24
        self.web_qr_label.adjustSize()
        self.web_qr_caption.adjustSize()
        bottom_offset = margin + (self.video_badge.height() + 8 if self.video_badge.isVisible() else 0)
        block_height = self.web_qr_label.height() + 4 + self.web_qr_caption.height()
        top = self.height() - bottom_offset - block_height
        self.web_qr_label.move(self.width() - self.web_qr_label.width() - margin, top)
        self.web_qr_label.raise_()
        self.web_qr_caption.move(self.width() - self.web_qr_caption.width() - margin, top + self.web_qr_label.height() + 4)
        self.web_qr_caption.raise_()

    def _position_face_overlay(self):
        pixmap = self.image_label.pixmap()
        if pixmap is None or pixmap.isNull():
            self.face_overlay.setGeometry(self.image_label.geometry())
            return
        label_rect = self.image_label.geometry()
        pw, ph = pixmap.width(), pixmap.height()
        x = label_rect.x() + (label_rect.width() - pw) // 2
        y = label_rect.y() + (label_rect.height() - ph) // 2
        self.face_overlay.setGeometry(x, y, pw, ph)
        self.face_overlay.raise_()

    def _position_face_status(self):
        margin = 24
        self.face_status_badge.move(margin, margin)
        self.face_status_badge.raise_()

    def _position_exif_panel(self):
        margin = 40
        self.exif_panel.setGeometry(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)
        self.exif_panel.raise_()

    def _position_filter_panel(self):
        margin = 40
        self.filter_panel.setGeometry(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)
        self.filter_panel.raise_()

    def _confirm_quit(self):
        """A stray Esc/q on a kiosk with a keyboard nearby otherwise takes
        the whole slideshow down with no way to notice why - unlike the
        remote control's Quit button, which already confirms via a JS
        confirm() dialog before sending the command."""
        self.timer.stop()
        # Built by hand rather than QMessageBox.question() so it can be styled.
        box = QMessageBox(self)
        box.setWindowTitle("Quit Photo Slideshow")
        box.setText("Quit the slideshow?")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        box.setStyleSheet(DIALOG_STYLESHEET)
        if box.exec() == QMessageBox.StandardButton.Yes:
            self.close()
        else:
            self._update_timer_state()
            self.setFocus()  # the modal dialog just had it; belt-and-suspenders on top of changeEvent()

    def changeEvent(self, event):
        """Reclaims keyboard focus whenever this window becomes the active
        one - a fullscreen kiosk app with no other widgets to interact with
        has no business ever NOT holding focus, but Qt/the window manager
        can still hand it elsewhere transiently (e.g. around the modal
        quit-confirmation dialog, or a compositor-level activation blip),
        after which keyPressEvent silently stops firing until something
        reclaims it."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.setFocus()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self._confirm_quit()
        elif key == Qt.Key.Key_Right:
            self.next_photo()
        elif key == Qt.Key.Key_Left:
            self.previous_photo()
        elif self.filter_picker_visible and key == Qt.Key.Key_Space:
            self._toggle_filter_selection()
        elif key in (Qt.Key.Key_Space, Qt.Key.Key_P):
            self.toggle_pause()
        elif key == Qt.Key.Key_I:
            self.toggle_exif()
        elif key == Qt.Key.Key_C:
            self.toggle_cast()
        elif key == Qt.Key.Key_R:
            self.rotate_current()
        elif key == Qt.Key.Key_X:
            self.hide_current()
        elif key == Qt.Key.Key_E:
            self.edit_details()
        elif key == Qt.Key.Key_H:
            self.toggle_help()
        elif key == Qt.Key.Key_F:
            self.toggle_filter_picker()
        elif key == Qt.Key.Key_V:
            self.toggle_faces()
        elif key == Qt.Key.Key_W:
            self.toggle_web_qr()
        elif key == Qt.Key.Key_N:
            self.toggle_recent()
        elif key == Qt.Key.Key_L:
            self.toggle_place_picker()
        elif self.filter_picker_visible and key == Qt.Key.Key_Up:
            self._move_filter_cursor(-1)
        elif self.filter_picker_visible and key == Qt.Key.Key_Down:
            self._move_filter_cursor(1)
        elif self.filter_picker_visible and key == Qt.Key.Key_PageUp:
            self._move_filter_cursor(-FILTER_PAGE_ROWS)
        elif self.filter_picker_visible and key == Qt.Key.Key_PageDown:
            self._move_filter_cursor(FILTER_PAGE_ROWS)
        elif self.filter_picker_visible and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._apply_filter_picker_selection()

    def closeEvent(self, event):
        self.busy_timer.stop()
        self.geocoder.stop()
        if self.inference is not None:
            self.inference.stop()
        if self.orientation is not None:
            self.orientation.stop()
        if self.classify is not None:
            self.classify.stop()
        if self.places is not None:
            self.places.stop()
        if self.prefs_client is not None:
            self.prefs_client.stop()
        if self.download_server is not None:
            self.download_server.stop()
        if self.cast_session is not None and self.casting:
            self.cast_session.stop()
        if self.video_player is not None:
            self.video_player.stop()
        if self.remote_control is not None:
            self.remote_control.stop()
        super().closeEvent(event)
