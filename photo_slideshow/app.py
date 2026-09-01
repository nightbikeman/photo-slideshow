"""Fullscreen photo slideshow: shows photos in random (non-repeating-until-
exhausted) order with a caption showing date + place name."""

from __future__ import annotations

import random
from datetime import datetime, time as dt_time
from pathlib import Path

import qrcode
from PIL import Image, ImageOps
from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsOpacityEffect, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from .chromecast import CastSession, render_captioned_image
from .chromecast import _HAVE_PYCHROMECAST as HAVE_PYCHROMECAST
from .download_server import DownloadServer
from .geocode import Geocoder, cache_key
from .indexer import PhotoEntry, read_exif_dump
from .remote_control import RemoteControlServer

PRELOAD_CACHE_SIZE = 4

HELP_TEXT = """Keyboard shortcuts

→          next photo
←          previous photo
Space / p  pause / resume
r          rotate current photo 90° clockwise
i          toggle photo info (EXIF + QR download code)
c          cast current photo to Chromecast
h          toggle this help
Esc / q    quit

While casting, a QR code near the top-left links to a mobile
web remote with buttons for all of the above except help."""


def _display_path(entry: PhotoEntry) -> str:
    return entry.display_source


def _format_date(entry: PhotoEntry) -> str:
    """Human-readable date, with a trailing '*' when it's a guess (file
    mtime, because neither Takeout JSON nor EXIF had a real date)."""
    if not entry.taken_dt:
        return ""
    date_str = f"{entry.taken_dt.strftime('%B')} {entry.taken_dt.day}, {entry.taken_dt.year}"
    return f"{date_str}*" if entry.date_is_guess else date_str


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Converts a Pillow image to a QPixmap via raw RGB bytes."""
    img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    qimage = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())  # copy(): QImage doesn't own `data`, which goes out of scope on return


def load_pixmap(path: str) -> QPixmap | None:
    """Loads an image file as a QPixmap, auto-rotating per EXIF orientation.
    Falls back to Pillow (needed for formats like HEIC that Qt can't decode
    on its own)."""
    pixmap = QPixmap(path)
    if not pixmap.isNull():
        return pixmap

    try:
        with Image.open(path) as img:
            return pil_to_qpixmap(ImageOps.exif_transpose(img))
    except Exception:
        return None


class _PreloadSignal(QObject):
    done = Signal(str, object)  # path, QPixmap|None


class _PreloadTask(QRunnable):
    def __init__(self, path: str, signal: _PreloadSignal):
        super().__init__()
        self._path = path
        self._signal = signal

    def run(self):
        self._signal.done.emit(self._path, load_pixmap(self._path))


class Playlist:
    """Random order over a fixed set of entries. Reshuffles once exhausted,
    swapping to avoid repeating the same photo back-to-back across the
    reshuffle boundary."""

    def __init__(self, entries: list[PhotoEntry]):
        self._entries = entries
        self._order: list[PhotoEntry] = []
        self._pos = -1
        self._reshuffle()

    def _reshuffle(self):
        last = self._order[-1] if self._order else None
        new_order = self._entries[:]
        random.shuffle(new_order)
        if last is not None and new_order and new_order[0] is last and len(new_order) > 1:
            new_order[0], new_order[1] = new_order[1], new_order[0]
        self._order = new_order
        self._pos = -1

    def next(self) -> PhotoEntry:
        self._pos += 1
        if self._pos >= len(self._order):
            self._reshuffle()
            self._pos = 0
        return self._order[self._pos]

    def peek_next(self) -> PhotoEntry:
        peek_pos = self._pos + 1
        if peek_pos >= len(self._order):
            return self._order[0]
        return self._order[peek_pos]


class SlideshowWindow(QWidget):
    def __init__(
        self,
        entries: list[PhotoEntry],
        interval_ms: int,
        fade_ms: int,
        geocode_cache_path: Path,
        user_agent: str,
        active_hours: tuple[dt_time, dt_time] | None = None,
        download_enabled: bool = True,
        download_port: int = 8420,
        download_ttl: float = 300.0,
        chromecast_name: str | None = None,
        chromecast_port: int = 8421,
        remote_control_enabled: bool = True,
        remote_control_port: int = 8422,
    ):
        super().__init__()
        self.setWindowTitle("Photo Slideshow")
        self.setStyleSheet("background-color: black;")
        self.fade_ms = fade_ms
        self.interval_ms = interval_ms
        self.active_hours = active_hours
        self.blanked = False
        self.download_ttl = download_ttl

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
                self.remote_control.start()
            except OSError:
                self.remote_control = None  # e.g. port already in use

        self.playlist = Playlist(entries)
        self.history: list[PhotoEntry] = []
        self.hist_pos = -1
        self.rotation_by_path: dict[str, int] = {}

        self.geocoder = Geocoder(geocode_cache_path, user_agent)
        self.geocoder.resolved.connect(self._on_geocode_resolved)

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

        self.video_badge = QLabel("▶", self)
        self.video_badge.setStyleSheet(
            "color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 6px 10px; font-size: 16px; font-weight: bold; border-radius: 6px;"
        )
        self.video_badge.hide()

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
        self.exif_panel.hide()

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
        date_str = _format_date(entry)
        place = self.geocoder.lookup(entry.lat, entry.lon) if entry.lat is not None and entry.lon is not None else None
        caption = "  ·  ".join(p for p in (place, date_str) if p)
        rotation = self.rotation_by_path.get(entry.path, 0)
        self.cast_session.push(render_captioned_image(entry, caption, rotation))

    def toggle_help(self):
        self.help_visible = not self.help_visible
        self.help_label.setVisible(self.help_visible)
        if self.help_visible:
            self._position_help()
        self._update_timer_state()

    # -- scheduling -------------------------------------------------------

    def _timer_should_run(self) -> bool:
        return (
            not self.timer_paused and not self.blanked and not self.exif_visible and not self.help_visible
        )

    def _update_timer_state(self):
        """(Re)starts the countdown if nothing is holding it back, else
        stops it. QTimer.start() on an already-running timer just resets
        its countdown, which is exactly what manual next/prev navigation
        wants too, so this single method covers both cases."""
        if self._timer_should_run():
            self.timer.start(self.interval_ms)
        else:
            self.timer.stop()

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
        if pixmap is None and display_path not in self._inflight_preloads:
            pixmap = load_pixmap(display_path)
            self._pixmap_cache[display_path] = pixmap
        self._apply_pixmap(pixmap)
        self._update_caption(entry)
        self.video_badge.setVisible(entry.is_video)
        if entry.is_video:
            self._position_video_badge()
        if self.exif_visible:
            self._update_exif_panel()
        if self.casting:
            self._push_to_cast(entry)

    def _apply_pixmap(self, pixmap: QPixmap | None):
        if pixmap is None:
            self.image_label.setText("(could not load image)")
            self.image_label.setStyleSheet("color: gray; font-size: 20px;")
            return
        current = getattr(self, "current_entry", None)
        rotation = self.rotation_by_path.get(current.path, 0) if current else 0
        if rotation:
            pixmap = pixmap.transformed(QTransform().rotate(rotation))
        scaled = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def rotate_current(self):
        entry = getattr(self, "current_entry", None)
        if entry is None:
            return
        self.rotation_by_path[entry.path] = (self.rotation_by_path.get(entry.path, 0) + 90) % 360
        self._apply_pixmap(self._pixmap_cache.get(_display_path(entry)))
        if self.casting:
            self._push_to_cast(entry)

    def _update_caption(self, entry: PhotoEntry):
        date_str = _format_date(entry)

        place = None
        if entry.lat is not None and entry.lon is not None:
            place = self.geocoder.lookup(entry.lat, entry.lon)

        parts = [p for p in (place, date_str) if p]
        self.caption_label.setText("  ·  ".join(parts) if parts else "")
        self.caption_label.adjustSize()
        self._position_caption()

    def _on_geocode_resolved(self, key: str, place_name: str):
        entry = getattr(self, "current_entry", None)
        if entry and entry.lat is not None and entry.lon is not None and cache_key(entry.lat, entry.lon) == key:
            self._update_caption(entry)
        if self.exif_visible and entry and entry.lat is not None and entry.lon is not None and cache_key(entry.lat, entry.lon) == key:
            self._update_exif_panel()

    def _update_exif_panel(self):
        entry = getattr(self, "current_entry", None)
        if entry is None:
            self.exif_content.setText("No photo loaded.")
            return

        lines = [
            f"File: {entry.path}",
            f"Dimensions: {entry.width} x {entry.height}" if entry.width else "Dimensions: unknown",
            f"Taken: {entry.taken_dt.isoformat() if entry.taken_dt else 'unknown'}"
            + (" (guessed from file date, not EXIF/Takeout)" if entry.date_is_guess else ""),
        ]
        if entry.lat is not None and entry.lon is not None:
            lines.append(f"GPS: {entry.lat:.6f}, {entry.lon:.6f}")
            place = self.geocoder.lookup(entry.lat, entry.lon)
            if place:
                lines.append(f"Location: {place}")
        else:
            lines.append("GPS: none")
        if entry.is_video:
            lines.append("Video: still frame shown, EXIF not applicable")

        lines.append("")
        lines.append("EXIF tags:")
        exif_rows = [] if entry.is_video else read_exif_dump(entry.path)
        if exif_rows:
            for name, value in sorted(exif_rows):
                lines.append(f"  {name}: {value}")
        else:
            lines.append("  (none found)")

        self.exif_content.setText("\n".join(lines))
        self._update_download_qr(entry)

    def _update_download_qr(self, entry: PhotoEntry):
        if self.download_server is None:
            self.qr_label.clear()
            self.qr_caption.clear()
            return
        token = self.download_server.issue_token(entry.path, self.download_ttl)
        url = self.download_server.build_url(token)
        qr_img = qrcode.make(url).convert("RGB")
        pixmap = pil_to_qpixmap(qr_img).scaled(
            220, 220, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        minutes = int(self.download_ttl // 60) or 1
        self.qr_label.setPixmap(pixmap)
        self.qr_caption.setText(f"Scan to download the original file.\nExpires in {minutes} min or after first use.")

    # -- preloading ---------------------------------------------------------

    def _preload(self, entry: PhotoEntry):
        display_path = _display_path(entry)
        if display_path in self._pixmap_cache or display_path in self._inflight_preloads:
            return
        self._inflight_preloads.add(display_path)
        self.thread_pool.start(_PreloadTask(display_path, self._preload_signal))

    def _on_preloaded(self, path: str, pixmap: QPixmap | None):
        self._inflight_preloads.discard(path)
        self._pixmap_cache[path] = pixmap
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
        self._position_video_badge()
        self._position_exif_panel()
        self._position_cast_badge()
        self._position_remote_qr()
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
        self.remote_qr_caption.raise_()

    def _position_video_badge(self):
        self.video_badge.adjustSize()
        margin = 24
        self.video_badge.move(
            self.width() - self.video_badge.width() - margin,
            self.height() - self.video_badge.height() - margin,
        )
        self.video_badge.raise_()

    def _position_exif_panel(self):
        margin = 40
        self.exif_panel.setGeometry(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)
        self.exif_panel.raise_()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        elif key == Qt.Key.Key_Right:
            self.next_photo()
        elif key == Qt.Key.Key_Left:
            self.previous_photo()
        elif key in (Qt.Key.Key_Space, Qt.Key.Key_P):
            self.toggle_pause()
        elif key == Qt.Key.Key_I:
            self.toggle_exif()
        elif key == Qt.Key.Key_C:
            self.toggle_cast()
        elif key == Qt.Key.Key_R:
            self.rotate_current()
        elif key == Qt.Key.Key_H:
            self.toggle_help()

    def closeEvent(self, event):
        self.geocoder.stop()
        if self.download_server is not None:
            self.download_server.stop()
        if self.cast_session is not None and self.casting:
            self.cast_session.stop()
        if self.remote_control is not None:
            self.remote_control.stop()
        super().closeEvent(event)
