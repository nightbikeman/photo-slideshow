"""Persists per-photo user preferences set from within the slideshow itself
- the 'r' manual rotation, the 'x' hide toggle, the 'e' location/description
override, and which photos have already been sent to the orientation-guessing
service (see orientation.py) - across restarts, keyed by absolute file path
(matching how SlideshowWindow.rotation_by_path already keyed entries in
memory before this module existed). A sibling of geocode.py's on-disk cache:
read once at startup, rewritten in full on every change."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple


class Prefs(NamedTuple):
    rotations: dict[str, int]
    hidden: set[str]
    oriented: set[str]
    locations: dict[str, str]
    descriptions: dict[str, str]


def empty_prefs() -> Prefs:
    return Prefs({}, set(), set(), {}, {})


def parse_prefs(data: dict) -> Prefs:
    """Shared by load_prefs (this module's file) and prefs_client.get_all
    (the service's GET /prefs) - both use the same JSON shape. Keys missing
    from an older file/service version just come back empty."""
    return Prefs(
        rotations={k: int(v) for k, v in (data.get("rotations") or {}).items()},
        hidden=set(data.get("hidden") or []),
        oriented=set(data.get("oriented") or []),
        locations={k: str(v) for k, v in (data.get("locations") or {}).items() if v},
        descriptions={k: str(v) for k, v in (data.get("descriptions") or {}).items() if v},
    )


def load_prefs(path: Path) -> Prefs:
    """A missing or corrupt file yields empty defaults rather than an error,
    same posture as geocode.load_cache."""
    if not path.is_file():
        return empty_prefs()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return empty_prefs()
    return parse_prefs(data)


def save_prefs(
    path: Path,
    rotation_by_path: dict[str, int],
    hidden_paths: set[str],
    oriented_paths: set[str],
    location_by_path: dict[str, str] | None = None,
    description_by_path: dict[str, str] | None = None,
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "rotations": rotation_by_path,
                "hidden": sorted(hidden_paths),
                "oriented": sorted(oriented_paths),
                "locations": location_by_path or {},
                "descriptions": description_by_path or {},
            }),
            encoding="utf-8",
        )
    except OSError:
        pass
