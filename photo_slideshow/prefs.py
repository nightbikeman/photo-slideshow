"""Persists per-photo user preferences set from within the slideshow itself
- the 'r' manual rotation, the 'x' hide toggle, and which photos have
already been sent to the orientation-guessing service (see orientation.py) -
across restarts, keyed by absolute file path (matching how
SlideshowWindow.rotation_by_path already keyed entries in memory before this
module existed). A sibling of geocode.py's on-disk cache: read once at
startup, rewritten in full on every change."""

from __future__ import annotations

import json
from pathlib import Path


def load_prefs(path: Path) -> tuple[dict[str, int], set[str], set[str]]:
    """Returns (rotation_by_path, hidden_paths, oriented_paths). A missing
    or corrupt file yields empty defaults rather than an error, same posture
    as geocode.load_cache."""
    if not path.is_file():
        return {}, set(), set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}, set(), set()
    rotations = {k: int(v) for k, v in (data.get("rotations") or {}).items()}
    hidden = set(data.get("hidden") or [])
    oriented = set(data.get("oriented") or [])
    return rotations, hidden, oriented


def save_prefs(
    path: Path, rotation_by_path: dict[str, int], hidden_paths: set[str], oriented_paths: set[str]
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "rotations": rotation_by_path,
                "hidden": sorted(hidden_paths),
                "oriented": sorted(oriented_paths),
            }),
            encoding="utf-8",
        )
    except OSError:
        pass
