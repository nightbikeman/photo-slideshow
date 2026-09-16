"""Resolves the photo library's entries in remote-library mode (see
config.py's `remote_library`) - fetches a pre-built index from a resize
service instead of walking a local directory (indexer.build_index).
Shared by main.py and web_main.py so both get the same caching/fallback
behavior."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .indexer import PhotoEntry
from .resize_client import ResizeClient, entry_from_dict


def load_remote_entries(resize_client: ResizeClient, cache_path: Path, rebuild: bool = False) -> list[PhotoEntry]:
    """Fetches the current index from the resize service, caching it to
    `cache_path` on success. On failure, falls back to whatever was last
    cached there, if anything - remote-library mode has no local copy of
    the library to index itself, so this cache is the only thing standing
    between a brief resize-service outage and not being able to start at
    all. Raises if the fetch fails and there's no usable cache."""
    try:
        entries = resize_client.rebuild_index() if rebuild else resize_client.get_index()
    except Exception as exc:
        if cache_path.is_file():
            print(f"warning: couldn't reach the resize service ({exc}) - using the last cached index", file=sys.stderr)
            return [entry_from_dict(d) for d in json.loads(cache_path.read_text())]
        raise RuntimeError(f"couldn't reach the resize service and no cached index exists: {exc}") from exc

    cache_path.write_text(json.dumps([asdict(e) for e in entries]))
    return entries
