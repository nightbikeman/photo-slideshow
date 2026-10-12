#!/usr/bin/env python3
"""Standalone resize service - see photo_slideshow/resize_service.py and
resize_client.py. Runs independently of the kiosk app/web viewer, typically
on a different (beefier) LAN box with fast local access to the same photo
library those read over a slower link (e.g. NFS from a Raspberry Pi).

Usage:
    python3 resize_main.py --root /home2/steve --port 8424

    # A second, named root - e.g. an Immich library alongside the existing
    # one above. Priority for cross-root duplicate photos (same file
    # content) is first-listed-wins, so put the source that should win on
    # a duplicate first. The existing root is deliberately left unnamed
    # (bare PATH, same as the single-root form above) rather than renamed
    # to something like takeout=/home2/steve - see resize_service.py's
    # module docstring for why: renaming it would change every one of its
    # entries' served path, silently orphaning every prefs entry already
    # saved against the old ones, not just the ones for photos that turn
    # out to be duplicates.
    python3 resize_main.py --root immich=/var/lib/immich/library --root /home2/steve --port 8424

Each --root is either a bare PATH (the *default* root - at most one of
these - whose entries are served with their plain root-relative path,
unprefixed) or NAME=PATH (a *named* root, repeatable - NAME must be
non-empty and contain no '/', and becomes the prefix every served path for
that root carries, e.g. "immich/sub/photo.jpg"). Either way, PATH must be
the same photo library the client(s) index, reachable here by whatever
local path this machine actually stores it at (which may well differ from
the client's own mount point for it - see the client's --resize-host
docs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from photo_slideshow.resize_service import ResizeServer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--root", dest="roots", action="append", required=True, metavar="[NAME=]PATH",
        help="A photo library root, repeatable. Bare PATH for the one default (unprefixed) root, "
             "NAME=PATH for any other. First listed wins on a cross-root duplicate.",
    )
    p.add_argument("--port", type=int, default=8424, help="Port to serve on (default: 8424).")
    return p.parse_args()


def parse_roots(raw_roots: list[str]) -> dict[str | None, Path]:
    roots: dict[str | None, Path] = {}
    for raw in raw_roots:
        if "=" in raw:
            name, _, raw_path = raw.partition("=")
            if not name:
                raise SystemExit(f"error: --root {raw!r}: use a bare PATH (no '=') for the default root, not an empty name")
            if "/" in name:
                raise SystemExit(f"error: --root name {name!r} must contain no '/'")
        else:
            name, raw_path = None, raw

        if name in roots:
            label = "default (unnamed)" if name is None else f"name {name!r}"
            raise SystemExit(f"error: --root {label} given more than once")
        path = Path(raw_path).expanduser()
        if not path.is_dir():
            raise SystemExit(f"error: {path} is not a directory")
        roots[name] = path
    return roots


def main():
    args = parse_args()
    roots = parse_roots(args.roots)

    server = ResizeServer(("0.0.0.0", args.port), roots)
    served = ", ".join(f"{name or '(default)'}={path}" for name, path in server.roots.items())
    print(f"Resize service serving {served} on port {server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
