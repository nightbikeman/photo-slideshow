"""Client for the companion photo-classification index service (see
README): a FastAPI service on the same LAN box as `--inference-host`
(default port 8095) that has pre-classified the whole photo library by
scene, detected object, and recognized face, and can be queried by
category label. Powers the 'f' keyword-filter picker and the mobile
remote's filter control, and (via the same service's /videos endpoint)
the set of videos excluded from random burst playback by
`--video-burst-exclude-category`. Purely optional and off unless
`--inference-host` is set; any request failure just leaves the filter
picker showing an error, or bursting fail-closed, rather than crashing."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import requests
from PySide6.QtCore import QObject, Signal

PAGE_LIMIT = 500
REQUEST_TIMEOUT = 10.0


@dataclass(frozen=True)
class Suggestion:
    label: str  # raw value sent as ?category=; also the cache key
    kind: str  # "scene" | "object" | "face" (classify), "location" | "recent" (app), "hill" | "area" (places)
    count: int

    @property
    def display(self) -> str:
        return f"{self.label} ({self.kind})" if self.kind in ("face", "hill", "area") else self.label


class ClassifyService(QObject):
    categories_loaded = Signal(object)  # list[Suggestion], count desc, null-face bucket excluded
    categories_failed = Signal(str)  # error message; nothing cached, retryable
    filter_resolved = Signal(str, object)  # label, frozenset[str] of relative paths
    filter_failed = Signal(str, str)  # label, error message; nothing cached, retryable
    video_exclusions_loaded = Signal(object)  # frozenset[str] of relative video paths to exclude from bursting
    video_exclusions_failed = Signal(str)  # error message; nothing cached, retryable

    def __init__(self, host: str, port: int, video_exclude_categories: list[str] | None = None, parent=None):
        super().__init__(parent)
        self._categories_url = f"http://{host}:{port}/categories"
        self._photos_url = f"http://{host}:{port}/photos"
        self._videos_url = f"http://{host}:{port}/videos"
        self._video_exclude_categories = video_exclude_categories or []
        self._categories: list[Suggestion] | None = None
        self._categories_pending = False
        self._filter_cache: dict[str, frozenset[str]] = {}
        self._filter_pending: set[str] = set()
        self._video_exclusions: frozenset[str] | None = None
        self._video_exclusions_pending = False
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()  # (kind, label) - label unused for "categories"/"video_exclusions"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def ensure_categories_loading(self):
        """Kicks off a background `/categories` fetch if one hasn't
        already completed or isn't already in flight; safe to call
        repeatedly (e.g. every time the picker is opened)."""
        if self._categories is not None or self._categories_pending:
            return
        self._categories_pending = True
        self._queue.put(("categories", ""))

    def cached_categories(self) -> list[Suggestion] | None:
        return self._categories

    def lookup_filter(self, label: str) -> frozenset[str] | None:
        """Returns the cached set of matching relative paths if known;
        otherwise enqueues a background paginated fetch (whose result
        arrives via `filter_resolved`) and returns None."""
        cached = self._filter_cache.get(label)
        if cached is not None:
            return cached
        if label not in self._filter_pending:
            self._filter_pending.add(label)
            self._queue.put(("filter", label))
        return None

    def ensure_video_exclusions_loading(self):
        """Kicks off a background fetch of every relative video path
        matching any of `video_exclude_categories`, if one hasn't already
        completed or isn't already in flight. No-op if no exclude
        categories were configured."""
        if not self._video_exclude_categories:
            return
        if self._video_exclusions is not None or self._video_exclusions_pending:
            return
        self._video_exclusions_pending = True
        self._queue.put(("video_exclusions", ""))

    def cached_video_exclusions(self) -> frozenset[str] | None:
        return self._video_exclusions

    def is_busy(self) -> bool:
        """True while a categories fetch, a keyword-filter fetch, or a
        video-exclusions fetch is in flight - drives the busy-indicator
        spinner in app.py (see SlideshowWindow._any_service_busy)."""
        return self._categories_pending or bool(self._filter_pending) or self._video_exclusions_pending

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                kind, label = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if kind == "categories":
                self._fetch_categories()
            elif kind == "video_exclusions":
                self._fetch_video_exclusions()
            else:
                self._fetch_filter(label)

    def _fetch_categories(self):
        try:
            resp = requests.get(self._categories_url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            self._categories_pending = False
            self.categories_failed.emit(str(exc))
            return

        merged: list[Suggestion] = []
        for kind in ("scene", "object", "face"):
            for item in data.get(kind, []):
                label = item.get("label")
                if not label:  # excludes the "unrecognized face" null bucket
                    continue
                merged.append(Suggestion(label=label, kind=kind, count=item.get("count", 0)))
        merged.sort(key=lambda s: s.count, reverse=True)

        self._categories = merged
        self._categories_pending = False
        self.categories_loaded.emit(merged)

    def _fetch_filter(self, label: str):
        paths: set[str] = set()
        offset = 0
        try:
            while True:
                resp = requests.get(
                    self._photos_url,
                    params={"category": label, "limit": PAGE_LIMIT, "offset": offset},
                    timeout=REQUEST_TIMEOUT,
                )
                resp.raise_for_status()
                batch = resp.json().get("photos", [])
                paths.update(p["path"] for p in batch)
                if len(batch) < PAGE_LIMIT:
                    break
                offset += PAGE_LIMIT
        except requests.RequestException as exc:
            self._filter_pending.discard(label)
            self.filter_failed.emit(label, str(exc))
            return

        result = frozenset(paths)
        self._filter_cache[label] = result
        self._filter_pending.discard(label)
        self.filter_resolved.emit(label, result)

    def _fetch_video_exclusions(self):
        """Unions matching relative video paths across every configured
        exclude category. Any single category's request failure aborts
        the whole batch (nothing cached, retryable) rather than caching a
        partial/under-exclusive result."""
        paths: set[str] = set()
        try:
            for label in self._video_exclude_categories:
                offset = 0
                while True:
                    resp = requests.get(
                        self._videos_url,
                        params={"category": label, "limit": PAGE_LIMIT, "offset": offset},
                        timeout=REQUEST_TIMEOUT,
                    )
                    resp.raise_for_status()
                    batch = resp.json().get("videos", [])
                    paths.update(v["path"] for v in batch)
                    if len(batch) < PAGE_LIMIT:
                        break
                    offset += PAGE_LIMIT
        except requests.RequestException as exc:
            self._video_exclusions_pending = False
            self.video_exclusions_failed.emit(str(exc))
            return

        result = frozenset(paths)
        self._video_exclusions = result
        self._video_exclusions_pending = False
        self.video_exclusions_loaded.emit(result)
