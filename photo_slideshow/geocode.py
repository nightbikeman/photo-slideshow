"""Background reverse-geocoding: turns (lat, lon) into a short place name
like "Kyoto, Japan" via OpenStreetMap's Nominatim, with a persistent on-disk
cache and rate limiting to respect Nominatim's 1 req/sec usage policy."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import requests
from PySide6.QtCore import QObject, Signal

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
MIN_REQUEST_INTERVAL = 1.1  # seconds; Nominatim's usage policy allows ~1 req/sec
ROUND_DP = 3  # ~110m buckets, dedupes nearby shots without over-merging places


def cache_key(lat: float, lon: float) -> str:
    return f"{round(lat, ROUND_DP)},{round(lon, ROUND_DP)}"


def load_cache(cache_path: Path) -> dict[str, str]:
    """Reads the on-disk geocode cache read-only, for a process that wants
    already-resolved place names without performing any live lookups of its
    own - avoids doubling Nominatim traffic and avoids two processes
    writing the same cache file concurrently. A missing file just yields
    an empty cache, not an error."""
    if not cache_path.is_file():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _place_name(address: dict) -> str:
    locality = next(
        (address[k] for k in ("city", "town", "village", "hamlet", "municipality", "county") if k in address),
        None,
    )
    country = address.get("country")
    parts = [p for p in (locality, country) if p]
    return ", ".join(parts) if parts else "Unknown location"


class Geocoder(QObject):
    resolved = Signal(str, str)  # cache_key, place_name

    def __init__(self, cache_path: Path, user_agent: str, parent=None):
        super().__init__(parent)
        self._cache_path = cache_path
        self._user_agent = user_agent
        self._cache: dict[str, str] = {}
        self._pending: set[str] = set()
        self._queue: queue.Queue[tuple[float, float]] = queue.Queue()
        self._last_request = 0.0
        self._stop = threading.Event()

        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._cache = {}

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def lookup(self, lat: float, lon: float) -> str | None:
        """Returns the cached place name if known; otherwise enqueues a
        background lookup (whose result arrives via the `resolved` signal)
        and returns None."""
        key = cache_key(lat, lon)
        if key in self._cache:
            return self._cache[key]
        if key not in self._pending:
            self._pending.add(key)
            self._queue.put((lat, lon))
        return None

    def cached_place(self, lat: float, lon: float) -> str | None:
        """Read-only cache check - unlike lookup(), never enqueues a
        background request. Used to aggregate already-resolved place names
        for the 'f' filter's location suggestions without triggering new
        network activity."""
        return self._cache.get(cache_key(lat, lon))

    def is_busy(self) -> bool:
        """True while at least one reverse-geocode lookup is enqueued or
        being rate-limited/waited on - drives the busy-indicator spinner in
        app.py (see SlideshowWindow._any_service_busy)."""
        return bool(self._pending)

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                lat, lon = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            key = cache_key(lat, lon)
            elapsed = time.monotonic() - self._last_request
            if elapsed < MIN_REQUEST_INTERVAL:
                time.sleep(MIN_REQUEST_INTERVAL - elapsed)
            self._last_request = time.monotonic()

            name = "Unknown location"
            try:
                resp = requests.get(
                    NOMINATIM_URL,
                    params={"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 10, "addressdetails": 1},
                    headers={"User-Agent": self._user_agent},
                    timeout=8,
                )
                if resp.ok:
                    name = _place_name(resp.json().get("address", {}))
            except requests.RequestException:
                self._pending.discard(key)
                continue  # network hiccup; don't cache, retry is possible on a later request for the same key

            self._cache[key] = name
            self._pending.discard(key)
            self._save_cache()
            self.resolved.emit(key, name)

    def _save_cache(self):
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        except OSError:
            pass
