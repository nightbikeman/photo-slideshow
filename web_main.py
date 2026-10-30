#!/usr/bin/env python3
"""Standalone, independent web photo viewer - a separate process/service
from the kiosk slideshow (main.py). Each browser that opens the page gets
its own auto-advancing, independently shuffled slideshow over the same
photo library, and this keeps working even when the kiosk app isn't
running.

Usage:
    python3 web_main.py --dir "/path/to/Takeout/Google Photos" --port 8423

Reads the same config file as the kiosk app (see config.example.yaml) -
CLI flags override the config file, which overrides built-in defaults. By
default ~/.config/photo-slideshow/config.yaml is used if present, even
without --config.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from photo_slideshow.classify import ClassifyService
from photo_slideshow.config import load_config, resolve_settings
from photo_slideshow.download_server import local_ip
from photo_slideshow.geocode import load_cache
from photo_slideshow.indexer import build_index, build_relative_index, cap_timelapses, filter_by_min_size, thin_bursts
from photo_slideshow.inference import InferenceService
from photo_slideshow.library import load_remote_entries
from photo_slideshow.places import PlacesService
from photo_slideshow.prefs import load_prefs
from photo_slideshow.prefs_client import PrefsClient, load_remote_prefs
from photo_slideshow.resize_client import ResizeClient, build_identity_relative_path_map
from photo_slideshow.web_viewer import WebViewerServer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="Path to a YAML config file (default: ~/.config/photo-slideshow/config.yaml if present).")
    p.add_argument("--dir", default=None, help="Folder to scan for photos (recursively). Required, via CLI or config file.")
    p.add_argument("--interval", type=float, default=None, help="Seconds each photo is shown before auto-advancing (default: 8).")
    p.add_argument("--fade-ms", type=int, default=None, help="Crossfade duration in ms, 0 to disable (default: 600).")
    p.add_argument("--cache-dir", default=None, help="Where the photo index and geocode cache live (shared with the kiosk app).")
    p.add_argument("--rebuild-index", action="store_true", default=None, help="Ignore the cached photo index and rescan everything.")
    p.add_argument(
        "--min-size", type=int, default=None,
        help="Skip photos smaller than this on their shortest side, in pixels (default: 640). Use 0 to disable.",
    )
    p.add_argument(
        "--burst-thin-seconds", type=float, default=None,
        help="Within a rapid-fire burst or time-lapse, keep roughly one photo every this many seconds (default: 5). Use 0 to disable.",
    )
    p.add_argument(
        "--timelapse-max-frames", type=int, default=None,
        help="Keep at most this many evenly spaced frames from each detected time-lapse (default: 20). Use 0 to disable.",
    )
    p.add_argument(
        "--exclude", action="append", default=None,
        help="Glob pattern (matched against file/directory names) to skip. Repeatable; adds to any 'exclude' list in the config file.",
    )
    p.add_argument(
        "--port", type=int, default=None, dest="web_viewer_port",
        help="Port to serve the web viewer on (default: 8423). Same setting the kiosk app's 'w' key uses to build its QR code.",
    )
    p.add_argument(
        "--remote-library",
        action="store_true",
        default=None,
        help="Fetch the photo index from --resize-host instead of scanning --dir locally. Requires --resize-host "
        "(config-file only otherwise, like --resize-host itself - see config.example.yaml).",
    )
    p.add_argument(
        "--prefs-host",
        default=None,
        help="Host/IP of a LAN box running the photo-prefs service - shares rotation/hidden state with the kiosk "
        "app and any other client instead of keeping it to this process only (config-file only otherwise, like "
        "--resize-host itself - see config.example.yaml).",
    )
    p.add_argument(
        "--prefs-port", type=int, default=None,
        help="Port of the photo-prefs service on --prefs-host (default: 8098).",
    )
    p.add_argument(
        "--places-host", default=None,
        help="Host/IP of a LAN box running the places service - nearby hill/protected-area names in the caption "
        "and the 'L' place filter (config-file only otherwise - see config.example.yaml).",
    )
    p.add_argument(
        "--places-port", type=int, default=None,
        help="Port of the places service on --places-host (default: 8100).",
    )
    return p.parse_args()


def progress_printer(i: int, total: int):
    if i == total or i % 200 == 0:
        print(f"\rIndexing photos: {i}/{total}", end="", flush=True)


def main():
    args = parse_args()
    # Not applicable to this process (no video bursting here) - resolve_settings()
    # unconditionally reads this attribute, so it must exist even though this
    # script has no --video-burst-exclude-category flag of its own.
    args.video_burst_exclude_category = None

    try:
        config_path = Path(args.config).expanduser() if args.config else None
        config = load_config(config_path)
        settings = resolve_settings(args, config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    geocode_cache_path = settings.cache_dir / "geocode-cache.json"
    library_label = "the remote library"

    if settings.remote_library:
        root = None
        if not settings.resize_host:
            print("error: remote_library requires resize_host to be set too", file=sys.stderr)
            sys.exit(1)
        index_key = hashlib.sha1(f"{settings.resize_host}:{settings.resize_port}".encode()).hexdigest()[:16]
        index_cache_path = settings.cache_dir / f"index-{index_key}.json"
        index_fetch_client = ResizeClient(settings.resize_host, settings.resize_port, {})
        try:
            entries = load_remote_entries(index_fetch_client, index_cache_path, rebuild=settings.rebuild_index)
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

    entries = filter_by_min_size(entries, settings.min_size)
    entries = thin_bursts(entries, settings.burst_thin_seconds)
    entries = cap_timelapses(entries, settings.timelapse_max_frames)

    prefs_path = settings.cache_dir / "photo-prefs.json"
    prefs_client = PrefsClient(settings.prefs_host, settings.prefs_port) if settings.prefs_host else None
    if prefs_client is not None:
        rotation_by_path, hidden_paths, _oriented_paths, location_by_path, description_by_path, date_by_path = load_remote_prefs(
            prefs_client, prefs_path
        )
    else:
        rotation_by_path, hidden_paths, _oriented_paths, location_by_path, description_by_path, date_by_path = load_prefs(prefs_path)

    if hidden_paths:
        entries = [e for e in entries if e.path not in hidden_paths]

    if not entries:
        print(f"error: no photos left under {library_label} after filtering", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(entries)} photos.")

    geocode_cache = load_cache(geocode_cache_path)

    # Same inference/classify services the kiosk app's 'v' (faces) and 'f'
    # (category filter) keys use - see web_viewer.py's module docstring for
    # why these are safe to drive from this thread-per-request HTTP server
    # instead of Qt's event loop.
    inference = None
    classify = None
    if settings.inference_host:
        # Built separately from the one WebViewerServer constructs internally
        # for /render - a second stateless HTTP client is cheap, and keeps
        # WebViewerServer's constructor taking plain host/port rather than a
        # pre-built client object.
        resize_client_for_inference = None
        if settings.resize_host:
            relative_path_by_path = (
                {e.path: rel for rel, e in build_relative_index(entries, root).items()}
                if root is not None
                else build_identity_relative_path_map(entries)
            )
            resize_client_for_inference = ResizeClient(settings.resize_host, settings.resize_port, relative_path_by_path)
        inference = InferenceService(
            settings.inference_host, settings.inference_image_port, settings.inference_scene_port,
            resize_client=resize_client_for_inference,
        )
        classify = ClassifyService(settings.inference_host, settings.inference_classify_port)
        classify.ensure_categories_loading()

    # Unlike the geocode cache above (a read-only snapshot, so this process
    # never adds to Nominatim traffic), places lookups are cheap LAN calls,
    # so this process resolves and sweeps them live, same as the kiosk.
    places = None
    if settings.places_host:
        places = PlacesService(settings.places_host, settings.places_port, settings.cache_dir / "places-cache.json")
        places.start_sweep(entries)

    server = WebViewerServer(
        entries=entries,
        geocode_cache=geocode_cache,
        port=settings.web_viewer_port,
        interval_ms=int(settings.interval * 1000),
        fade_ms=settings.fade_ms,
        photo_root=root,
        inference=inference,
        classify=classify,
        places=places,
        resize_host=settings.resize_host,
        resize_port=settings.resize_port,
        rotation_by_path=rotation_by_path,
        location_by_path=location_by_path,
        description_by_path=description_by_path,
        date_by_path=date_by_path,
        prefs_client=prefs_client,
    )
    print(f"Web viewer available at http://{local_ip()}:{server.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if inference is not None:
            inference.stop()
        if classify is not None:
            classify.stop()
        if places is not None:
            places.stop()
        if prefs_client is not None:
            prefs_client.stop()


if __name__ == "__main__":
    main()
