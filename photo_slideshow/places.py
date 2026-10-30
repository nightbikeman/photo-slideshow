"""Client for the companion places service (see README): a FastAPI service
on a LAN box (default port 8100) that turns (lat, lon) into a nearby named
hill (within ~500m, from the Database of British and Irish Hills) and any
protected areas the point falls inside (national parks, national
landscapes, national scenic areas). Richer than Nominatim's town/country
for outdoor photos, so the caption prepends it to the geocoded name.

Unlike Nominatim it's LAN-local and fast (~10ms/request), so besides the
on-demand lookup for whatever photo is on screen, the whole library is
swept in the background on startup - that's what lets the 'l' filter
picker list every hill/area across the library up front. Results are
cached permanently on disk (keyed the same way as the geocode cache), so
only the very first run actually sweeps anything.

Qt-independent under the hood (plain threading.Thread + queue, Signal
emission is a no-op with nothing connected), same as classify.py, so the
standalone web viewer drives it too."""

from __future__ import annotations

import itertools
import json
import os
import queue
import threading
from pathlib import Path

import requests
from PySide6.QtCore import QObject, Signal

from .geocode import cache_key

REQUEST_TIMEOUT = 5.0
_PRIORITY_NOW = 0  # the photo on screen
_PRIORITY_SWEEP = 1  # background whole-library sweep
SWEEP_SAVE_EVERY = 500  # so an interrupted first sweep doesn't start over from scratch


def format_place(info: dict | None) -> str | None:
    """e.g. "Scafell Pike (978 m), Lake District" - None when the point
    is near no hill and inside no area."""
    if not info:
        return None
    parts = []
    if info.get("hill"):
        height = info.get("height_m")
        parts.append(f"{info['hill']} ({round(height)} m)" if height is not None else info["hill"])
    parts += [a["name"] for a in info.get("areas") or []]
    return ", ".join(parts) if parts else None


def describe_place(info: dict | None) -> str | None:
    """Longer form for the 'i' overlay: hill height + distance, area
    designations spelled out."""
    if not info:
        return None
    parts = []
    if info.get("hill"):
        details = ["hill"]
        if info.get("height_m") is not None:
            details.append(f"{round(info['height_m'])} m")
        if info.get("distance_m") is not None:
            details.append(f"{round(info['distance_m'])} m away")
        parts.append(f"{info['hill']} ({', '.join(details)})")
    parts += [f"{a['name']} ({a.get('designation', 'area').replace('_', ' ')})" for a in info.get("areas") or []]
    return "; ".join(parts) if parts else None


def place_labels(info: dict | None) -> list[tuple[str, str]]:
    """(label, kind) pairs a photo with this info can be filtered by -
    kind is "hill" or "area"."""
    if not info:
        return []
    labels = [(info["hill"], "hill")] if info.get("hill") else []
    labels += [(a["name"], "area") for a in info.get("areas") or []]
    return labels


def _parse(payload: dict) -> dict:
    hill = payload.get("hill") or {}
    near = bool(hill.get("near"))
    return {
        "hill": hill.get("name") if near else None,
        "height_m": hill.get("height_m") if near else None,
        "distance_m": hill.get("distance_m") if near else None,
        "areas": [
            {"name": a["name"], "designation": a.get("designation", "")}
            for a in payload.get("areas") or []
            if a.get("name")
        ],
    }


class PlacesService(QObject):
    resolved = Signal(str, object)  # cache_key, info dict
    sweep_finished = Signal()

    def __init__(self, host: str, port: int, cache_path: Path, parent=None):
        super().__init__(parent)
        self._url = f"http://{host}:{port}/place"
        self._cache_path = cache_path
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._sweeping = False
        self._sweep_failed = False
        self._counter = itertools.count()  # tie-breaker so the queue never compares coords
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._stop = threading.Event()
        self._unsaved = 0

        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._cache = {}

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def cached(self, lat: float, lon: float) -> dict | None:
        """Read-only cache check - never enqueues a request."""
        return self._cache.get(cache_key(lat, lon))

    def lookup(self, lat: float, lon: float) -> dict | None:
        """Returns the cached info if known; otherwise enqueues a
        high-priority lookup (ahead of any sweep, whose result arrives via
        `resolved`) and returns None."""
        key = cache_key(lat, lon)
        info = self._cache.get(key)
        if info is not None:
            return info
        with self._lock:
            if key not in self._pending:
                self._pending.add(key)
                self._queue.put((_PRIORITY_NOW, next(self._counter), key, lat, lon))
        return None

    def start_sweep(self, entries) -> bool:
        """Enqueues every not-yet-cached GPS location among `entries` at low
        priority. A no-op (returning False) while a sweep is already
        running; safe to call again after one failed (service down), which
        is how a sweep gets retried. Emits `sweep_finished` once the queue
        drains (immediately if there was nothing to do)."""
        with self._lock:
            if self._sweeping:
                return False
            self._sweeping = True
            self._sweep_failed = False
            seen: set[str] = set()
            for e in entries:
                if e.lat is None or e.lon is None:
                    continue
                key = cache_key(e.lat, e.lon)
                if key in self._cache or key in self._pending or key in seen:
                    continue
                seen.add(key)
                self._pending.add(key)
                self._queue.put((_PRIORITY_SWEEP, next(self._counter), key, e.lat, e.lon))
            # Sentinel sorting after every sweep item queued so far.
            self._queue.put((_PRIORITY_SWEEP, next(self._counter), None, 0.0, 0.0))
        return True

    def is_sweeping(self) -> bool:
        return self._sweeping

    def sweep_failed(self) -> bool:
        return self._sweep_failed

    def is_busy(self) -> bool:
        return bool(self._pending)

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                priority, _, key, lat, lon = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if key is None:  # end-of-sweep sentinel
                with self._lock:
                    self._sweeping = False
                self._save_cache()
                self.sweep_finished.emit()
                continue
            if key in self._cache:
                with self._lock:
                    self._pending.discard(key)
                continue
            if priority == _PRIORITY_SWEEP and self._sweep_failed:
                with self._lock:
                    self._pending.discard(key)  # sweep abandoned - drain the rest without requesting
                continue

            lat_r, lon_r = (float(v) for v in key.split(","))
            try:
                resp = requests.get(self._url, params={"lat": lat_r, "lon": lon_r}, timeout=REQUEST_TIMEOUT)
                resp.raise_for_status()
                info = _parse(resp.json())
            except (requests.RequestException, ValueError, KeyError, TypeError):
                with self._lock:
                    self._pending.discard(key)
                    if priority == _PRIORITY_SWEEP:
                        self._sweep_failed = True  # service down: don't hammer it for the rest of the library
                continue

            self._cache[key] = info
            with self._lock:
                self._pending.discard(key)
            self._unsaved += 1
            if priority == _PRIORITY_NOW or self._unsaved >= SWEEP_SAVE_EVERY:
                self._save_cache()  # sweeps save in batches rather than rewriting the file per request
            self.resolved.emit(key, info)

    def _save_cache(self):
        """Atomic replace: the kiosk and the web viewer may share this file."""
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_name(f"{self._cache_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self._cache), encoding="utf-8")
            os.replace(tmp, self._cache_path)
            self._unsaved = 0
        except OSError:
            pass
