#!/usr/bin/env python3
"""Standalone resize service - see photo_slideshow/resize_service.py and
resize_client.py. Runs independently of the kiosk app/web viewer, typically
on a different (beefier) LAN box with fast local access to the same photo
library those read over a slower link (e.g. NFS from a Raspberry Pi).

Usage:
    python3 resize_main.py --root /home2/steve --port 8424

--root must be the same photo library the client(s) index, reachable here
by whatever local path this machine actually stores it at (which may well
differ from the client's own mount point for it - see the client's
--resize-host docs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from photo_slideshow.resize_service import ResizeServer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="Local path to the photo library clients will send paths relative to.")
    p.add_argument("--port", type=int, default=8424, help="Port to serve on (default: 8424).")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).expanduser()
    if not root.is_dir():
        raise SystemExit(f"error: {root} is not a directory")

    server = ResizeServer(("0.0.0.0", args.port), root)
    print(f"Resize service serving {root} on port {server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
