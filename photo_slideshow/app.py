"""Fullscreen photo slideshow: shows photos in random (non-repeating-until-
exhausted) order with a caption showing date + place name."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QWidget

from .geocode import Geocoder, cache_key
from .indexer import PhotoEntry

PRELOAD_CACHE_SIZE = 4


def load_pixmap(path: str) -> QPixmap | None:
    """Loads an image file as a QPixmap, auto-rotating per EXIF orientation.
    Falls back to Pillow (needed for formats like HEIC that Qt can't decode
    on its own)."""
    pixmap = QPixmap(path)
    if not pixmap.isNull():
        return pixmap

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            data = img.tobytes("raw", "RGB")
            qimage = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
            return QPixmap.fromImage(qimage.copy())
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
    ):
        super().__init__()
        self.setWindowTitle("Photo Slideshow")
        self.setStyleSheet("background-color: black;")
        self.fade_ms = fade_ms
        self.interval_ms = interval_ms

        self.playlist = Playlist(entries)
        self.history: list[PhotoEntry] = []
        self.hist_pos = -1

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

        self.fade_anim = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.fade_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.timer_paused = False
        self._pending_entry: PhotoEntry | None = None
        self._fade_phase: str | None = None
        self.fade_anim.finished.connect(self._on_fade_finished)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_photo)
        self.timer.start(self.interval_ms)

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
        if not self.timer_paused:
            self.timer.start(self.interval_ms)

    def previous_photo(self):
        if self.hist_pos <= 0:
            return
        self.hist_pos -= 1
        self._advance(self.history[self.hist_pos], animate=True)
        if not self.timer_paused:
            self.timer.start(self.interval_ms)

    def toggle_pause(self):
        self.timer_paused = not self.timer_paused
        if self.timer_paused:
            self.timer.stop()
            self.pause_label.show()
            self._position_pause_indicator()
        else:
            self.timer.start(self.interval_ms)
            self.pause_label.hide()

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
        pixmap = self._pixmap_cache.get(entry.path)
        if pixmap is None and entry.path not in self._inflight_preloads:
            pixmap = load_pixmap(entry.path)
            self._pixmap_cache[entry.path] = pixmap
        self._apply_pixmap(pixmap)
        self._update_caption(entry)

    def _apply_pixmap(self, pixmap: QPixmap | None):
        if pixmap is None:
            self.image_label.setText("(could not load image)")
            self.image_label.setStyleSheet("color: gray; font-size: 20px;")
            return
        scaled = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def _update_caption(self, entry: PhotoEntry):
        date_str = ""
        if entry.taken_dt:
            date_str = f"{entry.taken_dt.strftime('%B')} {entry.taken_dt.day}, {entry.taken_dt.year}"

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

    # -- preloading ---------------------------------------------------------

    def _preload(self, entry: PhotoEntry):
        if entry.path in self._pixmap_cache or entry.path in self._inflight_preloads:
            return
        self._inflight_preloads.add(entry.path)
        self.thread_pool.start(_PreloadTask(entry.path, self._preload_signal))

    def _on_preloaded(self, path: str, pixmap: QPixmap | None):
        self._inflight_preloads.discard(path)
        self._pixmap_cache[path] = pixmap
        if len(self._pixmap_cache) > PRELOAD_CACHE_SIZE:
            oldest = next(iter(self._pixmap_cache))
            if oldest != getattr(self.current_entry, "path", None):
                del self._pixmap_cache[oldest]

    # -- Qt events ------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.image_label.setGeometry(self.rect())
        if self.image_label.pixmap():
            self._apply_pixmap(self._pixmap_cache.get(getattr(self.current_entry, "path", None)))
        self._position_caption()
        self._position_pause_indicator()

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

    def closeEvent(self, event):
        self.geocoder.stop()
        super().closeEvent(event)
