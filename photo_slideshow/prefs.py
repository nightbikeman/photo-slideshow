"""Persists per-photo user preferences set from within the slideshow itself
- the 'r' manual rotation, the 'x' hide toggle, the 'e' location/description/
date override, and which photos have already been sent to the orientation-guessing
service (see orientation.py) - across restarts, keyed by absolute file path
(matching how SlideshowWindow.rotation_by_path already keyed entries in
memory before this module existed). A sibling of geocode.py's on-disk cache:
read once at startup, rewritten in full on every change."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple


class Prefs(NamedTuple):
    rotations: dict[str, int]
    hidden: set[str]
    oriented: set[str]
    locations: dict[str, str]
    descriptions: dict[str, str]
    dates: dict[str, str]


def empty_prefs() -> Prefs:
    return Prefs({}, set(), set(), {}, {}, {})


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
        dates={k: str(v) for k, v in (data.get("dates") or {}).items() if v},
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
    date_by_path: dict[str, str] | None = None,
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
                "dates": date_by_path or {},
            }),
            encoding="utf-8",
        )
    except OSError:
        pass


# -- entered dates ('e') -------------------------------------------------------
#
# The prefs service stores a partial-precision ISO 8601 date - "YYYY",
# "YYYY-MM" or "YYYY-MM-DD", whichever the person actually knows. People
# type them the European way instead ("25-12-1982", "nov 82"), so
# parse_partial_date translates and partial_date_to_input goes back again.

_MONTHS = {
    name: i
    for i, names in enumerate(
        (
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
            ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
            ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}
_PARTIAL_DATE_FORMATS = {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}


def _year(token: str, today: date | None = None) -> int:
    """A 4-digit year as-is; a 2-digit one is this century up to the
    current year, last century beyond it ("82" -> 1982, "25" -> 2025)."""
    if len(token) == 4:
        return int(token)
    if len(token) != 2:
        raise ValueError(f"not a year: {token!r}")
    yy = int(token)
    this_year = (today or date.today()).year
    century = this_year - this_year % 100
    return century + yy if yy <= this_year % 100 else century - 100 + yy


def parse_partial_date(text: str, today: date | None = None) -> str | None:
    """User input -> the service's "YYYY" / "YYYY-MM" / "YYYY-MM-DD", or
    None for blank (clears it). Raises ValueError for anything else, or for
    a date that doesn't exist (31-02-2014) - caught in the 'e' dialog,
    rather than lost to a 422 from the fire-and-forget PATCH."""
    tokens = [t for t in re.split(r"[\s/.,-]+", text.strip().lower()) if t]
    if not tokens:
        return None
    bad = ValueError(f"not a date: {text!r}")
    day = month = None
    if all(t.isdigit() for t in tokens):
        if len(tokens[0]) == 4:  # year first - ISO, "2014-05-04"
            if len(tokens) > 3 or any(len(t) > 2 for t in tokens[1:]):
                raise bad
            year = int(tokens[0])
            if len(tokens) > 1:
                month = int(tokens[1])
            if len(tokens) > 2:
                day = int(tokens[2])
        else:  # European - "25-12-1982", "12-1982"
            *day_month, year_token = tokens
            if not 1 <= len(day_month) <= 2 or any(len(t) > 2 for t in day_month):
                raise bad
            year = _year(year_token, today)
            month = int(day_month[-1])
            if len(day_month) == 2:
                day = int(day_month[0])
    else:  # month name - "nov 82", "4 November 1982"
        if len(tokens) not in (2, 3) or tokens[-2] not in _MONTHS or not tokens[-1].isdigit():
            raise bad
        if len(tokens) == 3:
            if not tokens[0].isdigit() or len(tokens[0]) > 2:
                raise bad
            day = int(tokens[0])
        month, year = _MONTHS[tokens[-2]], _year(tokens[-1], today)
    value = f"{year:04d}"
    if month is not None:
        value += f"-{month:02d}"
        if day is not None:
            value += f"-{day:02d}"
    datetime.strptime(value, _PARTIAL_DATE_FORMATS[len(value)])  # rejects month 13, Feb 30, ...
    return value


def format_partial_date(value: str) -> str:
    """"2014" -> "2014", "2014-05" -> "May 2014", "2014-05-04" -> "May 4,
    2014" - the caption style indexer.format_date already uses."""
    parsed = datetime.strptime(value, _PARTIAL_DATE_FORMATS[len(value)])
    if len(value) == 4:
        return value
    if len(value) == 7:
        return f"{parsed.strftime('%B')} {parsed.year}"
    return f"{parsed.strftime('%B')} {parsed.day}, {parsed.year}"


def partial_date_to_input(value: str) -> str:
    """The stored ISO form back into how it'd be typed: "2014-05-04" ->
    "04-05-2014", "2014-05" -> "05-2014"."""
    return "-".join(reversed(value.split("-")))
