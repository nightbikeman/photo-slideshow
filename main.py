#!/usr/bin/env python3
"""Fullscreen random photo slideshow, reading photos + metadata from a local
folder (e.g. a Google Takeout export) and captioning each photo with its
date and a reverse-geocoded place name.

Usage:
    python3 main.py --dir "/path/to/Takeout/Google Photos" --interval 10

Settings can also come from a YAML config file (see config.example.yaml) —
CLI flags override the config file, which overrides built-in defaults. By
default ~/.config/photo-slideshow/config.yaml is used if present, even
without --config.

See README.md for how to get a Takeout export and for all options.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from photo_slideshow.app import SlideshowWindow
from photo_slideshow.config import load_config, resolve_settings
from photo_slideshow.indexer import build_index, cap_timelapses, filter_by_min_size, thin_bursts
from photo_slideshow.library import load_remote_entries
from photo_slideshow.prefs import load_prefs
from photo_slideshow.prefs_client import PrefsClient, load_remote_prefs
from photo_slideshow.resize_client import ResizeClient

BASE_USER_AGENT = "photo-slideshow-app/1.0 (+local personal use)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="Path to a YAML config file (default: ~/.config/photo-slideshow/config.yaml if present).")
    p.add_argument("--dir", default=None, help="Folder to scan for photos (recursively). Required, via CLI or config file, unless --remote-library is set.")
    p.add_argument(
        "--remote-library",
        action="store_true",
        default=None,
        help="Fetch the photo index from --resize-host instead of scanning --dir locally - for a client with no "
        "(or only slow, e.g. NFS) local access to the library. Requires --resize-host. --dir is not needed in "
        "this mode.",
    )
    p.add_argument("--interval", type=float, default=None, help="Seconds each photo is shown (default: 8).")
    p.add_argument("--fade-ms", type=int, default=None, help="Crossfade duration in ms, 0 to disable (default: 600).")
    p.add_argument("--cache-dir", default=None, help="Where to cache the photo index and geocode results.")
    p.add_argument("--rebuild-index", action="store_true", default=None, help="Ignore the cached photo index and rescan everything.")
    p.add_argument(
        "--min-size",
        type=int,
        default=None,
        help="Skip photos smaller than this on their shortest side, in pixels (default: 640). Use 0 to disable.",
    )
    p.add_argument(
        "--burst-thin-seconds",
        type=float,
        default=None,
        help="Within a rapid-fire burst or time-lapse, keep roughly one photo every this many seconds so it doesn't dominate the shuffle (default: 5). Use 0 to disable.",
    )
    p.add_argument(
        "--timelapse-max-frames",
        type=int,
        default=None,
        help="Keep at most this many evenly spaced frames from each detected time-lapse (default: 20). Use 0 to disable.",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Glob pattern (matched against file/directory names) to skip, e.g. --exclude Trash --exclude 'Screenshot*'. "
        "Repeatable; adds to any 'exclude' list in the config file.",
    )
    p.add_argument(
        "--active-hours",
        default=None,
        help='Only show the slideshow during this window, e.g. "07:00-23:00" (overnight ranges like "20:00-06:00" '
        "are supported); outside it the screen just goes black. Unset means always active.",
    )
    p.add_argument(
        "--contact",
        default=None,
        help="Optional contact info (name/email/URL) appended to the User-Agent sent to the OpenStreetMap "
        "Nominatim geocoding service, per its usage policy. Not set by default.",
    )
    p.add_argument(
        "--no-download",
        action="store_false",
        dest="download_enabled",
        default=None,
        help="Disable the QR-code download link on the EXIF ('i') overlay. Enabled by default.",
    )
    p.add_argument(
        "--download-port",
        type=int,
        default=None,
        help="Port for the local-network photo download server (default: 8420).",
    )
    p.add_argument(
        "--download-ttl",
        type=float,
        default=None,
        help="Seconds a download QR code stays valid before expiring (default: 300). Each link also only works once.",
    )
    p.add_argument(
        "--chromecast-name",
        default=None,
        help="Friendly name of a Chromecast on the local network to cast to with the 'c' key. Unset disables casting.",
    )
    p.add_argument(
        "--chromecast-port",
        type=int,
        default=None,
        help="Port used to serve the currently-cast photo to the Chromecast (default: 8421).",
    )
    p.add_argument(
        "--no-remote-control",
        action="store_false",
        dest="remote_control_enabled",
        default=None,
        help="Disable the mobile web remote control page. Enabled by default.",
    )
    p.add_argument(
        "--remote-control-port",
        type=int,
        default=None,
        help="Port for the mobile web remote control page (default: 8422).",
    )
    p.add_argument(
        "--web-viewer-port",
        type=int,
        default=None,
        help="Port the independent web viewer (a separate process, see web_main.py) runs on - used here only to "
        "build the QR code shown by the 'w' key (default: 8423).",
    )
    p.add_argument(
        "--inference-host",
        default=None,
        help="Host/IP of a LAN box running the image-service (scene classification + object/face detection) "
        "described in the README - adds that info to the EXIF ('i') overlay. Unset disables it entirely.",
    )
    p.add_argument(
        "--inference-image-port",
        type=int,
        default=None,
        help="Port of image-service's /analyze endpoint (object + face detection) on --inference-host (default: 8092).",
    )
    p.add_argument(
        "--inference-scene-port",
        type=int,
        default=None,
        help="Port of scene-service's /classify endpoint (Places365 scene classification) on --inference-host (default: 8093).",
    )
    p.add_argument(
        "--inference-classify-port",
        type=int,
        default=None,
        help="Port of the category/keyword-filter service's endpoints on --inference-host, used by the 'f' filter picker (default: 8095).",
    )
    p.add_argument(
        "--inference-orientation-port",
        type=int,
        default=None,
        help="Port of the orientation-guessing service's /classify-orientation endpoint on --inference-host "
        "(default: 8096). Used automatically, with no key press needed, for any photo whose EXIF has no usable "
        "orientation tag - see --orientation-min-confidence.",
    )
    p.add_argument(
        "--orientation-min-confidence",
        type=float,
        default=None,
        help="Minimum confidence (0-1) the orientation-guessing service must report before its guess is applied "
        "to a photo with no EXIF orientation info; below this the photo is just left as-is (default: 0.6). "
        "Requires --inference-host.",
    )
    p.add_argument(
        "--prefs-host",
        default=None,
        help="Host/IP of a LAN box running the photo-prefs service - centralizes per-photo rotation/hidden/"
        "orientation-checked state that would otherwise live only in this machine's local cache "
        "(--cache-dir/photo-prefs.json), so it's shared with every other client (other kiosks, the web "
        "viewer). Unset (the default) keeps using the local file only, as before. If the service is "
        "unreachable at startup, the last successfully-fetched copy of it (cached locally) is used instead.",
    )
    p.add_argument(
        "--prefs-port",
        type=int,
        default=None,
        help="Port of the photo-prefs service on --prefs-host (default: 8098).",
    )
    p.add_argument(
        "--resize-host",
        default=None,
        help="Host/IP of a LAN box running the resize service (see resize_main.py) to offload photo "
        "decode/resize/JPEG-encode work to (used for casting - see --chromecast-name) - handy when this "
        "machine's own disk access to the photo library is slow (e.g. NFS) or its CPU is weak. Unset renders "
        "locally, as before.",
    )
    p.add_argument(
        "--resize-port",
        type=int,
        default=None,
        help="Port of the resize service on --resize-host (default: 8424).",
    )
    p.add_argument(
        "--places-host",
        default=None,
        help="Host/IP of a LAN box running the places service - adds a nearby named hill and any national "
        "park/landscape/scenic area to the caption, ahead of the geocoded town/country, and powers the 'l' "
        "place filter. Unset (the default) disables this - no requests are made.",
    )
    p.add_argument(
        "--places-port",
        type=int,
        default=None,
        help="Port of the places service on --places-host (default: 8100).",
    )
    p.add_argument(
        "--video-burst-seconds",
        type=float,
        default=None,
        help="When a video's turn comes up, play this many seconds of it live (silently) from a random start "
        "offset instead of just showing its still frame (default: 5). Use 0 to disable, keeping today's "
        "always-a-still behavior.",
    )
    p.add_argument(
        "--video-burst-exclude-category",
        action="append",
        default=None,
        help="Category label (scene/object/face, as classified by the service on --inference-classify-port) "
        "whose videos should never live-burst, only ever show their still frame. Repeatable; adds to any "
        "'video_burst_exclude_category' list in the config file. Requires --inference-host.",
    )
    p.add_argument(
        "--recent-count",
        type=int,
        default=None,
        help="How many of the most-recently-taken photos the 'n' key filters down to (default: 200).",
    )
    return p.parse_args()


def progress_printer(i: int, total: int):
    if i == total or i % 200 == 0:
        print(f"\rIndexing photos: {i}/{total}", end="", flush=True)


def main():
    args = parse_args()

    try:
        config_path = Path(args.config).expanduser() if args.config else None
        config = load_config(config_path)
        settings = resolve_settings(args, config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    geocode_cache_path = settings.cache_dir / "geocode-cache.json"
    prefs_path = settings.cache_dir / "photo-prefs.json"
    prefs_client = PrefsClient(settings.prefs_host, settings.prefs_port) if settings.prefs_host else None
    if prefs_client is not None:
        rotation_by_path, hidden_paths, oriented_paths, location_by_path, description_by_path, date_by_path = load_remote_prefs(
            prefs_client, prefs_path
        )
    else:
        rotation_by_path, hidden_paths, oriented_paths, location_by_path, description_by_path, date_by_path = load_prefs(prefs_path)
    library_label = "the remote library"

    if settings.remote_library:
        root = None
        if not settings.resize_host:
            print("error: remote_library requires resize_host (or --resize-host) to be set too", file=sys.stderr)
            sys.exit(1)
        index_key = hashlib.sha1(f"{settings.resize_host}:{settings.resize_port}".encode()).hexdigest()[:16]
        index_cache_path = settings.cache_dir / f"index-{index_key}.json"
        # relative_path_by_path is unused for this call - get_index()/rebuild_index()
        # don't touch /render at all - so an empty map is fine here.
        resize_client = ResizeClient(settings.resize_host, settings.resize_port, {})
        try:
            entries = load_remote_entries(resize_client, index_cache_path, rebuild=settings.rebuild_index)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        root = settings.dir
        library_label = str(root)
        if not root.is_dir():
            print(f"error: {root} is not a directory", file=sys.stderr)
            sys.exit(1)
        index_key = hashlib.sha1(str(root.resolve()).encode()).hexdigest()[:16]
        index_cache_path = settings.cache_dir / f"index-{index_key}.json"
        entries = build_index(
            root,
            index_cache_path,
            rebuild=settings.rebuild_index,
            progress_cb=progress_printer,
            exclude_patterns=settings.exclude,
            thumb_cache_dir=settings.cache_dir / "thumbs",
        )
        print()

    if not entries:
        print(f"error: no photos found under {library_label}", file=sys.stderr)
        sys.exit(1)

    before = len(entries)
    entries = filter_by_min_size(entries, settings.min_size)
    skipped = before - len(entries)
    if skipped:
        print(f"Skipping {skipped} photo(s) smaller than {settings.min_size}px on their shortest side.")

    if not entries:
        print(f"error: no photos at least {settings.min_size}px found under {library_label}", file=sys.stderr)
        sys.exit(1)

    before = len(entries)
    entries = thin_bursts(entries, settings.burst_thin_seconds)
    thinned = before - len(entries)
    if thinned:
        print(f"Thinned {thinned} photo(s) from dense time-lapse/burst sequences (kept ~1 every {settings.burst_thin_seconds:g}s).")

    before = len(entries)
    entries = cap_timelapses(entries, settings.timelapse_max_frames)
    capped = before - len(entries)
    if capped:
        print(f"Capped {capped} time-lapse frame(s) (max {settings.timelapse_max_frames} per time-lapse).")

    if hidden_paths:
        before = len(entries)
        entries = [e for e in entries if e.path not in hidden_paths]
        hidden_count = before - len(entries)
        if hidden_count:
            print(f"Skipping {hidden_count} photo(s) hidden with the 'x' key.")

    if not entries:
        print(f"error: no photos left under {library_label} - all hidden with the 'x' key", file=sys.stderr)
        sys.exit(1)

    with_location = sum(1 for e in entries if e.lat is not None)
    with_video = sum(1 for e in entries if e.is_video)
    print(f"Loaded {len(entries)} photos ({with_location} with GPS data, {with_video} video stills).")

    user_agent = BASE_USER_AGENT + (f" contact: {settings.contact}" if settings.contact else "")

    video_burst_exclude_category = settings.video_burst_exclude_category
    if video_burst_exclude_category and not settings.inference_host:
        print(
            "warning: --video-burst-exclude-category requires --inference-host; "
            "video category exclusion is disabled, bursts are unfiltered.",
            file=sys.stderr,
        )
        video_burst_exclude_category = []

    app = QApplication(sys.argv)
    window = SlideshowWindow(
        entries=entries,
        photo_root=root,
        interval_ms=int(settings.interval * 1000),
        fade_ms=settings.fade_ms,
        geocode_cache_path=geocode_cache_path,
        user_agent=user_agent,
        prefs_path=prefs_path,
        prefs_client=prefs_client,
        rotation_by_path=rotation_by_path,
        hidden_paths=hidden_paths,
        oriented_paths=oriented_paths,
        location_by_path=location_by_path,
        description_by_path=description_by_path,
        date_by_path=date_by_path,
        active_hours=settings.active_hours,
        download_enabled=settings.download_enabled,
        download_port=settings.download_port,
        download_ttl=settings.download_ttl,
        chromecast_name=settings.chromecast_name,
        chromecast_port=settings.chromecast_port,
        remote_control_enabled=settings.remote_control_enabled,
        remote_control_port=settings.remote_control_port,
        web_viewer_port=settings.web_viewer_port,
        inference_host=settings.inference_host,
        inference_image_port=settings.inference_image_port,
        inference_scene_port=settings.inference_scene_port,
        inference_classify_port=settings.inference_classify_port,
        inference_orientation_port=settings.inference_orientation_port,
        orientation_min_confidence=settings.orientation_min_confidence,
        resize_host=settings.resize_host,
        resize_port=settings.resize_port,
        places_host=settings.places_host,
        places_port=settings.places_port,
        video_burst_seconds=settings.video_burst_seconds,
        video_burst_exclude_category=video_burst_exclude_category,
        recent_count=settings.recent_count,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
