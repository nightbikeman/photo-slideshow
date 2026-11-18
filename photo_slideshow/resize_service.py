"""Standalone companion service: does the decode/resize/JPEG-encode work
behind render_captioned_image, plus indexing (build_index) and the on-demand
EXIF/video-metadata dumps, all on request - for a client (the kiosk app or
the web viewer) to offload to instead of touching the photo library's files
directly. Meant to run on a beefier LAN box with fast local disk access to
the same photo library the client might otherwise only reach over a slow
link (e.g. NFS from a Raspberry Pi). Trusted-LAN, no-auth, same posture as
this project's other companion services (image-service, scene-service,
classify-service) - just for local file I/O work instead of ML inference.

Can serve more than one root at once (e.g. an Immich library alongside an
older Google Takeout export of the same photos) - see resize_main.py's
repeatable `--root`. At most one root may be the *default* (unnamed) root -
`--root PATH`, no name - whose entries are served with their plain
root-relative path, exactly as a single-root deployment always has been.
Every other root is *named* - `--root NAME=PATH` - and its entries are
served with that name prefixed on (e.g. "immich/sub/photo.jpg"). The
default root exists purely for backward/upgrade compatibility: per-photo
prefs (hide/rotate/orientation-checked) are keyed by this exact served
path on the prefs service, so giving every pre-existing deployment's root
a name the moment a second root is added would silently orphan every
single prefs entry already saved against it, not just the ones for photos
that turn out to be duplicates - keeping it as THE default root means its
served paths don't change at all when a new named root is added alongside
it. The client always sends back the exact path a root-relative lookup
needs (whichever form), which is resolved against the matching root and
checked to still be under it before opening anything, so a client can't be
used to read arbitrary files off this machine. When the same photo (by
exact file content) exists under more than one root, only the copy from
the highest-priority root (first in --root order, default or named) is
kept - see indexer.dedupe_entries.

Indexing (`/index`) is lazy and cached in memory (rebuilt only via
`/index/rebuild`, or restarting the service) - reuses indexer.py's own
on-disk cache (under CACHE_DIR_NAME, inside each root) so a restart doesn't
mean rescanning everything from scratch either. That cache directory (and
any pre-existing one under the same name found on disk) is excluded from
the walk itself, so the service never indexes its own cache files as if
they were library photos."""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .image_render import render_captioned_image
from .indexer import (
    PhotoEntry,
    build_index,
    dedupe_entries,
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
        """Resolves a path to a real file under the matching root, or
        returns None if it can't be. Tries it as a NAME-prefixed path
        first (e.g. "immich/sub/photo.jpg", matched against a *named*
        root); if the leading segment isn't a configured name, falls back
        to treating the whole string as relative to the *default*
        (unnamed) root, if one is configured - this is what keeps a
        pre-existing single-root deployment's paths (and so its already-
        saved prefs) working unchanged when a second, named root is added
        (see this module's docstring), and also what a client with no
        knowledge of root names at all still relies on (the plain
        `--resize-host`, non-`--remote-library` mode - see app.py's/
        web_viewer.py's `_relative_path_by_path`, built from the client's
        own local `dir`, independent of what this service's /index
        returns). A deployment with no default root at all (every root
        named) has nothing to fall back to, so an unrecognized leading
        segment there is just rejected - including "..", which is never a
        configured root name, so plain traversal ("../../etc/passwd")
        with no default root configured is rejected right here, before any
        filesystem resolution happens. An absolute path is rejected the
        same way a traversal is: joining a Path with one discards the root
        entirely, which is exactly why containment is checked after the
        fact rather than trusting the join."""
        root_name, _, rest = relative_path.partition("/")
        root = self.server.roots.get(root_name)
        if root is None:
            root = self.server.roots.get(None)
            if root is None:
                return None
            rest = relative_path
        target = (root / rest).resolve()
        try:
            target.relative_to(root)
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
        elif parts.path == "/original":
            self._handle_original(parse_qs(parts.query))
        else:
            self.send_error(404)

    def do_POST(self):
        parts = urlparse(self.path)
        if parts.path == "/render":
            self._handle_render()
        elif parts.path == "/index/rebuild":
            rebuild_root = (parse_qs(parts.query).get("root") or [None])[0]
            if rebuild_root is not None and rebuild_root not in self.server.roots:
                self.send_error(400)
                return
            # No ?root= - rebuild every root (the historical, parameterless
            # contract). With ?root=<name>, rebuild only that one - the
            # other(s) are reused from memory, not forced to rescan.
            self._handle_index(rebuild=rebuild_root is None, rebuild_root=rebuild_root)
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

    def _handle_index(self, rebuild: bool, rebuild_root: str | None = None):
        served_entries = self.server.get_entries(rebuild=rebuild, rebuild_root=rebuild_root)
        self._write_json({"entries": served_entries})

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

    def _handle_original(self, query: dict):
        """The untouched original file's bytes - for a client that has no
        copy of the library itself (remote-library mode, e.g. kiwi with no
        NFS mount) but still needs the real file, like the kiosk's QR-code
        photo download. Streamed in chunks rather than read whole, since
        it may well be a large video."""
        target = self._require_path_param(query)
        if target is None:
            return
        try:
            f = target.open("rb")
        except OSError:
            self.send_error(404)
            return
        with f:
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(f, self.wfile)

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
    def __init__(self, address: tuple[str, int], roots: dict[str | None, Path]):
        super().__init__(address, _Handler)
        if not roots:
            raise ValueError("at least one root is required")
        for name in roots:
            if name is not None and (not name or "/" in name):
                raise ValueError(f"invalid root name {name!r}: must be non-empty and contain no '/'")

        # Priority = dict order (first wins on a cross-root content_hash
        # collision - see indexer.dedupe_entries), preserved since dict
        # insertion order is guaranteed. At most one entry may have key
        # None (the default/unnamed root) - a dict can only ever hold one
        # None key anyway, so that's enforced for free.
        self.roots: dict[str | None, Path] = {name: path.resolve() for name, path in roots.items()}
        self.cache_dirs: dict[str | None, Path] = {}
        self.index_cache_paths: dict[str | None, Path] = {}
        self.thumb_cache_dirs: dict[str | None, Path] = {}
        for name, root in self.roots.items():
            cache_dir = root / CACHE_DIR_NAME
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_dirs[name] = cache_dir
            self.index_cache_paths[name] = cache_dir / "index.json"
            self.thumb_cache_dirs[name] = cache_dir / "thumbs"

        self._index_lock = threading.Lock()
        # Keyed by root name, holding indexer.py's own raw PhotoEntry
        # objects exactly as build_index() returns them - real, absolute
        # filesystem paths, since render_captioned_image opens
        # entry.display_source directly. The root-name-prefixed, root-relative
        # paths a client actually sees are a serving-layer-only concern,
        # computed from these in _rebuild_served_state below - never baked
        # into the entries themselves, so a render lookup always has a real
        # path to open.
        self._raw_entries_by_root: dict[str | None, list[PhotoEntry]] = {}
        # served relative_path (name-prefixed, or plain for the default
        # root) -> the raw entry (absolute paths intact) it came from -
        # used both by /render's orientation-reuse lookup and to build the
        # served JSON below.
        self.entries_by_relative_path: dict[str, PhotoEntry] = {}
        self._served_entries: list[dict] = []  # /index's response body, precomputed at merge time

    def _build_one_root(self, name: str | None, rebuild: bool) -> list[PhotoEntry]:
        return build_index(
            self.roots[name],
            self.index_cache_paths[name],
            rebuild=rebuild,
            max_workers=INDEX_MAX_WORKERS,
            exclude_patterns=[CACHE_DIR_NAME, *LEGACY_CACHE_DIR_NAMES],
            thumb_cache_dir=self.thumb_cache_dirs[name],
        )

    def _rebuild_served_state(self):
        """Recomputes entries_by_relative_path and _served_entries from the
        current self._raw_entries_by_root - dedup, then derive each
        survivor's served path from its real one (name-prefixed for a
        named root, plain for the default root), without mutating the raw
        entry itself."""
        merged = dedupe_entries([(name, self._raw_entries_by_root[name]) for name in self.roots])
        self.entries_by_relative_path = {}
        served = []
        for name, entry in merged:
            root = self.roots[name]
            relative = str(Path(entry.path).relative_to(root))
            served_path = relative if name is None else f"{name}/{relative}"
            self.entries_by_relative_path[served_path] = entry
            d = asdict(entry)
            d["path"] = served_path
            if entry.display_path is not None:
                display_relative = str(Path(entry.display_path).relative_to(root))
                d["display_path"] = display_relative if name is None else f"{name}/{display_relative}"
            served.append(d)
        self._served_entries = served

    def get_entries(self, rebuild: bool = False, rebuild_root: str | None = None) -> list[dict]:
        """Lazily builds (or returns the already-built) merged, deduped
        index across every configured root, serialized ready for /index's
        response - the first /index call on a fresh service pays
        indexer.py's usual cold-index cost per root (still much faster here
        than over NFS on weaker hardware); every call after that, and every
        restart, is fast thanks to indexer.py's own on-disk cache under each
        root's `cache_dir`. `rebuild_root` rebuilds just that one named root
        (the others are reused from memory, or built for the first time if
        this is the first call) - useful for refreshing one root without
        paying the cost of a full rescan of every root."""
        with self._index_lock:
            if rebuild or rebuild_root is not None or not self._raw_entries_by_root:
                for name in self.roots:
                    # `rebuild_root is not None` guards this comparison -
                    # not just belt-and-suspenders: `rebuild_root` is "no
                    # specific root requested" when None, but None is ALSO
                    # the real dict key for the default/unnamed root, so a
                    # bare `name == rebuild_root` would wrongly force a
                    # full rescan of the default root on every plain,
                    # should-be-cheap GET /index.
                    force_rebuild = rebuild or (rebuild_root is not None and name == rebuild_root)
                    if force_rebuild or name not in self._raw_entries_by_root:
                        self._raw_entries_by_root[name] = self._build_one_root(name, rebuild=force_rebuild)
                self._rebuild_served_state()
            return self._served_entries
