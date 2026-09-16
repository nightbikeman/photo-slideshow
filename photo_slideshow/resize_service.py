"""Standalone companion service: does the decode/resize/JPEG-encode work
behind render_captioned_image, plus indexing (build_index) and the on-demand
EXIF/video-metadata dumps, all on request - for a client (the kiosk app or
the web viewer) to offload to instead of touching the photo library's files
directly. Meant to run on a beefier LAN box with fast local disk access to
the same photo library the client might otherwise only reach over a slow
link (e.g. NFS from a Raspberry Pi). Trusted-LAN, no-auth, same posture as
this project's other companion services (image-service, scene-service,
classify-service) - just for local file I/O work instead of ML inference.

The client always sends a path *relative* to this service's configured
--root (never an absolute path - see resize_client.py), which is resolved
and checked to still be under --root before opening anything, so a client
can't be used to read arbitrary files off this machine.

Indexing (`/index`) is lazy and cached in memory (rebuilt only via
`/index/rebuild`, or restarting the service) - reuses indexer.py's own
on-disk cache (under CACHE_DIR_NAME, inside --root) so a restart doesn't
mean rescanning everything from scratch either. That cache directory (and
any pre-existing one under the same name found on disk) is excluded from
the walk itself, so the service never indexes its own cache files as if
they were library photos."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .image_render import render_captioned_image
from .indexer import (
    PhotoEntry,
    build_index,
    build_relative_index,
    exif_orientation,
    read_exif_dump,
    read_video_metadata_dump,
)

CACHE_DIR_NAME = ".resize-service-cache"
# build_index()'s own default concurrency (min(32, cpu_count * 4)) badly
# oversubscribes here: video thumbnail extraction (cv2.VideoCapture) holds a
# large decoded frame buffer per in-flight worker, and 32-way concurrency
# against a real ~57k-photo/~6k-video library was observed pinning memory
# against even a 4GB cgroup cap and thrashing to a near-standstill. Capping
# at actual core count keeps every core busy without the 4x oversubscription.
INDEX_MAX_WORKERS = os.cpu_count() or 4
# Other cache-directory names, past or present, that might already exist
# under --root and must never be walked as if they were library photos -
# e.g. a directory built by an earlier, manual "index on the fast box,
# copy the result over" workflow.
LEGACY_CACHE_DIR_NAMES = [".photo-slideshow-index-cache"]


class _Handler(BaseHTTPRequestHandler):
    server: "ResizeServer"

    def log_message(self, format, *args):
        pass

    def _resolve_relative_path(self, relative_path: str) -> Path | None:
        """Resolves `relative_path` under the server's --root, or returns
        None if it escapes that root (e.g. "../../etc/passwd", or an
        absolute path - joining a Path with one discards the root
        entirely, which is exactly why this checks containment after the
        fact rather than trusting the join)."""
        target = (self.server.root / relative_path).resolve()
        try:
            target.relative_to(self.server.root)
        except ValueError:
            return None
        return target

    def _write_json(self, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parts = urlparse(self.path)
        if parts.path == "/index":
            self._handle_index(rebuild=False)
        elif parts.path == "/exif":
            self._handle_exif(parse_qs(parts.query))
        elif parts.path == "/video-metadata":
            self._handle_video_metadata(parse_qs(parts.query))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/render":
            self._handle_render()
        elif self.path == "/index/rebuild":
            self._handle_index(rebuild=True)
        else:
            self.send_error(404)

    def _handle_render(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            relative_path = payload["path"]
            caption = payload.get("caption", "")
            rotation = int(payload.get("rotation", 0))
            correct_exif = bool(payload.get("correct_exif", True))
        except (json.JSONDecodeError, KeyError, ValueError):
            self.send_error(400)
            return

        target = self._resolve_relative_path(relative_path)
        if target is None:
            self.send_error(403)  # escapes the configured root - not served, regardless of whether it exists
            return
        if not target.is_file():
            self.send_error(404)
            return

        # Reuse the already-indexed entry's orientation if the index has
        # been built (see /index) - avoids a redundant file open on every
        # single render once that's warm. Falls back to reading it fresh
        # (a throwaway PhotoEntry, everything else defaulted/unused here)
        # when nothing's indexed yet, e.g. before the first /index call.
        indexed_entry = self.server.entries_by_relative_path.get(relative_path)
        if indexed_entry is not None:
            entry = indexed_entry
        else:
            orientation = exif_orientation(target) if correct_exif else 1
            entry = PhotoEntry(
                path=str(target), mtime=0, size=0, taken_ts=None, lat=None, lon=None, exif_orientation=orientation
            )
        try:
            data = render_captioned_image(entry, caption, rotation, correct_exif=correct_exif)
        except OSError:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle_index(self, rebuild: bool):
        entries = self.server.get_entries(rebuild=rebuild)
        root = self.server.root
        serialized = []
        for entry in entries:
            d = asdict(entry)
            # Relative to this service's own root - same "never a machine-local
            # absolute path" contract /render, /exif, and /video-metadata already
            # use - so a remote-library client can send `path`/`display_path`
            # straight back to those endpoints with no separate mapping of its own.
            d["path"] = str(Path(entry.path).relative_to(root))
            if entry.display_path is not None:
                d["display_path"] = str(Path(entry.display_path).relative_to(root))
            serialized.append(d)
        self._write_json({"entries": serialized})

    def _handle_exif(self, query: dict):
        target = self._require_path_param(query)
        if target is None:
            return
        self._write_json({"rows": read_exif_dump(str(target))})

    def _handle_video_metadata(self, query: dict):
        target = self._require_path_param(query)
        if target is None:
            return
        self._write_json({"rows": read_video_metadata_dump(str(target))})

    def _require_path_param(self, query: dict) -> Path | None:
        relative_path = (query.get("path") or [None])[0]
        if not relative_path:
            self.send_error(400)
            return None
        target = self._resolve_relative_path(relative_path)
        if target is None:
            self.send_error(403)
            return None
        if not target.is_file():
            self.send_error(404)
            return None
        return target


class ResizeServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], root: Path):
        super().__init__(address, _Handler)
        self.root = root.resolve()
        self.cache_dir = self.root / CACHE_DIR_NAME
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_cache_path = self.cache_dir / "index.json"
        self.thumb_cache_dir = self.cache_dir / "thumbs"
        self._index_lock = threading.Lock()
        self.entries: list[PhotoEntry] = []
        self.entries_by_relative_path: dict[str, PhotoEntry] = {}

    def get_entries(self, rebuild: bool = False) -> list[PhotoEntry]:
        """Lazily builds (or returns the already-built) index - the first
        /index call on a fresh service pays indexer.py's usual cold-index
        cost (still much faster here than over NFS on weaker hardware);
        every call after that, and every restart, is fast thanks to
        indexer.py's own on-disk cache under `cache_dir`."""
        with self._index_lock:
            if rebuild or not self.entries:
                self.entries = build_index(
                    self.root,
                    self.index_cache_path,
                    rebuild=rebuild,
                    max_workers=INDEX_MAX_WORKERS,
                    exclude_patterns=[CACHE_DIR_NAME, *LEGACY_CACHE_DIR_NAMES],
                    thumb_cache_dir=self.thumb_cache_dir,
                )
                self.entries_by_relative_path = build_relative_index(self.entries, self.root)
            return self.entries
