#!/usr/bin/env python3
"""Fullscreen random photo slideshow, reading photos + metadata from a local
folder (e.g. a Google Takeout export) and captioning each photo with its
date and a reverse-geocoded place name.

Usage:
    python3 main.py --dir "/path/to/Takeout/Google Photos" --interval 10

See README.md for how to get a Takeout export and for all options.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from photo_slideshow.app import SlideshowWindow
from photo_slideshow.indexer import build_index

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "photo-slideshow"
BASE_USER_AGENT = "photo-slideshow-app/1.0 (+local personal use)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, type=Path, help="Folder to scan for photos (recursively).")
    p.add_argument("--interval", type=float, default=8.0, help="Seconds each photo is shown (default: 8).")
    p.add_argument("--fade-ms", type=int, default=600, help="Crossfade duration in ms, 0 to disable (default: 600).")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Where to cache the photo index and geocode results.")
    p.add_argument("--rebuild-index", action="store_true", help="Ignore the cached photo index and rescan everything.")
    p.add_argument(
        "--min-size",
        type=int,
        default=640,
        help="Skip photos smaller than this on their shortest side, in pixels (default: 640). Use 0 to disable.",
    )
    p.add_argument(
        "--contact",
        default=None,
        help="Optional contact info (name/email/URL) appended to the User-Agent sent to the OpenStreetMap "
        "Nominatim geocoding service, per its usage policy. Not set by default.",
    )
    return p.parse_args()


def progress_printer(i: int, total: int):
    if i == total or i % 200 == 0:
        print(f"\rIndexing photos: {i}/{total}", end="", flush=True)


def main():
    args = parse_args()

    root = args.dir.expanduser()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        sys.exit(1)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    index_key = hashlib.sha1(str(root.resolve()).encode()).hexdigest()[:16]
    index_cache_path = args.cache_dir / f"index-{index_key}.json"
    geocode_cache_path = args.cache_dir / "geocode-cache.json"

    entries = build_index(root, index_cache_path, rebuild=args.rebuild_index, progress_cb=progress_printer)
    print()

    if not entries:
        print(f"error: no photos found under {root}", file=sys.stderr)
        sys.exit(1)

    if args.min_size > 0:
        before = len(entries)
        entries = [
            e for e in entries
            if e.width is None or e.height is None or min(e.width, e.height) >= args.min_size
        ]
        skipped = before - len(entries)
        if skipped:
            print(f"Skipping {skipped} photo(s) smaller than {args.min_size}px on their shortest side.")

    if not entries:
        print(f"error: no photos at least {args.min_size}px found under {root}", file=sys.stderr)
        sys.exit(1)

    with_location = sum(1 for e in entries if e.lat is not None)
    print(f"Loaded {len(entries)} photos ({with_location} with GPS data).")

    user_agent = BASE_USER_AGENT + (f" contact: {args.contact}" if args.contact else "")

    app = QApplication(sys.argv)
    window = SlideshowWindow(
        entries=entries,
        interval_ms=int(args.interval * 1000),
        fade_ms=args.fade_ms,
        geocode_cache_path=geocode_cache_path,
        user_agent=user_agent,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
