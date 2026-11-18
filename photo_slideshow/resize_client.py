"""Client for the optional standalone resize service (see
resize_service.py/resize_main.py) - offloads decode/resize/JPEG-encode
work, indexing, and on-demand EXIF/video-metadata dumps to a beefier LAN
box with fast local disk access to the same photo library, rather than
doing that work on whatever (possibly weak, possibly NFS-mounted) machine
is asking.

Purely optional and off unless --resize-host is set: any failure (host
unreachable, timeout, no relative-path mapping for this entry) is left to
the caller to catch and fall back to doing the work locally, same posture
as this project's other optional LAN services. `get_index`/`get_index_rebuild`
are the one exception - see their own docstrings."""

from __future__ import annotations

from dataclasses import fields

import requests

from .indexer import PhotoEntry

REQUEST_TIMEOUT = 20.0
ORIGINAL_TIMEOUT = 120.0  # an original can be a large video, not just a small rendered JPEG
INDEX_TIMEOUT = 300.0  # a cold index build can take a while even on a fast box with a huge library

_ENTRY_FIELDS = {f.name for f in fields(PhotoEntry)}


def entry_from_dict(data: dict) -> PhotoEntry:
    """Builds a PhotoEntry from a plain dict (an /index response row, or a
    row read back from the on-disk index cache in remote-library mode -
    see library.py), tolerating extra keys a newer PhotoEntry schema (on
    the resize service, or from a stale local cache) might carry that this
    client's own indexer.py doesn't know about yet."""
    return PhotoEntry(**{k: v for k, v in data.items() if k in _ENTRY_FIELDS})


def build_identity_relative_path_map(entries: list[PhotoEntry]) -> dict[str, str]:
    """The relative_path_by_path map for remote-library mode (see config.py's
    `remote_library`): entries came from the resize service's own /index,
    whose paths are already relative to its root - both entry.path and (for
    videos) entry.display_path (the extracted still-frame thumbnail, itself
    just another file under that same root, unlike in non-remote mode where
    it's a machine-local cache file) are already valid relative ids, with no
    local root to derive one from."""
    mapping = {entry.path: entry.path for entry in entries}
    for entry in entries:
        if entry.display_path is not None:
            mapping[entry.display_path] = entry.display_path
    return mapping


class ResizeClient:
    def __init__(self, host: str, port: int, relative_path_by_path: dict[str, str]):
        self._base_url = f"http://{host}:{port}"
        self._relative_path_by_path = relative_path_by_path

    def render(self, entry: PhotoEntry, caption: str, rotation: int, correct_exif: bool = True) -> bytes:
        # entry.display_source, not entry.path: for a video this is the
        # still-frame thumbnail, which only remote-library mode's identity map
        # (see build_identity_relative_path_map) knows how to resolve - a
        # KeyError here for a video in non-remote mode is correct, falling
        # back to reading the (machine-local) thumbnail file directly.
        relative_path = self._relative_path_by_path[entry.display_source]
        resp = requests.post(
            f"{self._base_url}/render",
            json={"path": relative_path, "caption": caption, "rotation": rotation, "correct_exif": correct_exif},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.content

    def get_exif(self, entry: PhotoEntry) -> list[tuple[str, str]]:
        return self._get_dump("/exif", entry)

    def get_video_metadata(self, entry: PhotoEntry) -> list[tuple[str, str]]:
        return self._get_dump("/video-metadata", entry)

    def get_original(self, entry: PhotoEntry) -> bytes:
        """The untouched original file (entry.path, not the display
        source - for a video this is the video itself, not its still
        frame)."""
        relative_path = self._relative_path_by_path[entry.path]  # KeyError -> caller falls back to local
        resp = requests.get(f"{self._base_url}/original", params={"path": relative_path}, timeout=ORIGINAL_TIMEOUT)
        resp.raise_for_status()
        return resp.content

    def _get_dump(self, route: str, entry: PhotoEntry) -> list[tuple[str, str]]:
        relative_path = self._relative_path_by_path[entry.path]  # KeyError -> caller falls back to local
        resp = requests.get(f"{self._base_url}{route}", params={"path": relative_path}, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return [tuple(row) for row in resp.json()["rows"]]

    def get_index(self) -> list[PhotoEntry]:
        """Fetches the service's current index - built fresh on its first
        call there, cached (in memory, and on its own disk) after that.
        Unlike `render`/`get_exif`/`get_video_metadata`, there's no local
        fallback for this one: without a pre-built local index of its own
        (the whole point of remote-library mode - see config.py's
        `remote_library`), a caller has nothing to fall back to."""
        resp = requests.get(f"{self._base_url}/index", timeout=INDEX_TIMEOUT)
        resp.raise_for_status()
        return [entry_from_dict(d) for d in resp.json()["entries"]]

    def rebuild_index(self) -> list[PhotoEntry]:
        resp = requests.post(f"{self._base_url}/index/rebuild", timeout=INDEX_TIMEOUT)
        resp.raise_for_status()
        return [entry_from_dict(d) for d in resp.json()["entries"]]
