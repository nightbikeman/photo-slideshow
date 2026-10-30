"""HTTP client for the shared photo-prefs-service on the LAN (see README) -
centralizes the per-photo rotation/hidden/orientation-checked/location/
description/date state that
used to live in each client's own local photo-prefs.json (see prefs.py,
still used here as the offline fallback cache - see load_remote_prefs).

Reads (GET /prefs) happen once at startup, synchronously - same posture as
resize_client.py's get_index(). Writes (rotate/hide/orientation-guess
resolving) go through a background thread + queue, fire-and-forget, so a
slow or unreachable service never blocks the caller (the Qt UI thread for
the kiosk app, or a request-handling thread for the web viewer) - same
posture as geocode.py/inference.py/orientation.py's own background
workers, just with no result to report back: nothing depends on a write's
outcome, since the caller's own in-memory state is already correct for the
rest of this run regardless of whether the write actually lands."""

from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from urllib.parse import quote

import requests

from .prefs import Prefs, empty_prefs, load_prefs, parse_prefs, save_prefs

REQUEST_TIMEOUT = 10.0
INDEX_TIMEOUT = 30.0  # the bulk GET /prefs fetch - generous, matches resize_client.get_index()'s posture


class PrefsClient:
    def __init__(self, host: str, port: int):
        self._base_url = f"http://{host}:{port}"
        self._queue: queue.Queue[tuple[str, dict]] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def get_all(self) -> Prefs:
        """Synchronous bulk fetch of every non-default row - see
        load_remote_prefs below for the cache-fallback wrapper callers
        should actually use at startup."""
        resp = requests.get(f"{self._base_url}/prefs", timeout=INDEX_TIMEOUT)
        resp.raise_for_status()
        return parse_prefs(resp.json())

    def patch(self, relative_path: str, **fields):
        """Fire-and-forget partial update (any subset of rotation_degrees/
        hidden/oriented/location/description/date - None clears a field) - enqueues and returns immediately."""
        self._queue.put((relative_path, fields))

    def stop(self):
        self._stop.set()

    def _worker(self):
        while not self._stop.is_set():
            try:
                relative_path, fields = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                # quote()'s default safe="/" keeps path separators literal -
                # confirmed against the live service, which routes on a
                # multi-segment path parameter (e.g. "a/b/c.jpg" as one
                # path, not a 404) - only individual segment characters
                # (spaces, parens, ...) need escaping.
                requests.patch(
                    f"{self._base_url}/prefs/{quote(relative_path)}",
                    json=fields, timeout=REQUEST_TIMEOUT,
                )
            except requests.RequestException as exc:
                print(f"warning: couldn't save preference for {relative_path!r}: {exc}", file=sys.stderr)


def load_remote_prefs(client: PrefsClient, cache_path: Path) -> Prefs:
    """Fetches the current prefs from the service, caching to `cache_path`
    (in prefs.py's own on-disk shape) on success - same fallback posture as
    library.py's load_remote_entries: on failure, falls back to whatever
    was last cached there, if anything; empty defaults if not."""
    try:
        prefs = client.get_all()
    except Exception as exc:
        if cache_path.is_file():
            print(f"warning: couldn't reach the prefs service ({exc}) - using the last cached copy", file=sys.stderr)
            return load_prefs(cache_path)
        print(f"warning: couldn't reach the prefs service ({exc}) - starting with no saved preferences", file=sys.stderr)
        return empty_prefs()
    save_prefs(cache_path, *prefs)
    return prefs
