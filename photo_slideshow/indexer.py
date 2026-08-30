"""Scans a Google Takeout export (or any local photo folder) and builds an
index of (path, taken time, GPS coordinates), caching results on disk so
repeat launches skip re-reading EXIF/JSON for unchanged files."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


@dataclass
class PhotoEntry:
    path: str
    mtime: float
    size: int
    taken_ts: float | None  # epoch seconds, best-effort
    lat: float | None
    lon: float | None
    width: int | None = None
    height: int | None = None

    @property
    def taken_dt(self) -> datetime | None:
        return datetime.fromtimestamp(self.taken_ts) if self.taken_ts else None


def _rational_to_deg(value) -> float:
    d, m, s = value
    return float(d) + float(m) / 60.0 + float(s) / 3600.0


def _image_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None, None


def _exif_metadata(path: Path) -> tuple[float | None, float | None, float | None]:
    """Returns (taken_ts, lat, lon) read from EXIF, any of which may be None."""
    taken_ts = lat = lon = None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None, None, None

            exif_sub_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            raw = exif_sub_ifd.get(36867) or exif.get(306)  # DateTimeOriginal, else top-level DateTime
            if raw:
                try:
                    taken_ts = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S").timestamp()
                except ValueError:
                    pass

            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if gps_ifd:
                lat_val = gps_ifd.get(2)
                lat_ref = gps_ifd.get(1)
                lon_val = gps_ifd.get(4)
                lon_ref = gps_ifd.get(3)
                if lat_val and lon_val:
                    lat = _rational_to_deg(lat_val)
                    if lat_ref == "S":
                        lat = -lat
                    lon = _rational_to_deg(lon_val)
                    if lon_ref == "W":
                        lon = -lon
    except Exception:
        pass
    return taken_ts, lat, lon


def _load_json_title_index(directory: Path) -> dict[str, Path]:
    """Maps a photo's original filename (per the JSON "title" field) to its
    Takeout sidecar path, for every *.json file directly in `directory`.
    Needed because Takeout truncates long sidecar filenames, so the sidecar
    for "some-very-long-filename.jpg" won't be a simple "<name>.json"."""
    index: dict[str, Path] = {}
    try:
        for entry in directory.iterdir():
            if entry.suffix != ".json":
                continue
            try:
                data = json.loads(entry.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            title = data.get("title")
            if title:
                index[title] = entry
    except OSError:
        pass
    return index


def _takeout_metadata(image_path: Path, json_title_index: dict[str, Path]) -> tuple[float | None, float | None, float | None]:
    candidates = [
        image_path.with_name(image_path.name + ".json"),
        image_path.with_name(image_path.name + ".supplemental-metadata.json"),
    ]
    sidecar = next((c for c in candidates if c.is_file()), None)
    if sidecar is None:
        sidecar = json_title_index.get(image_path.name)
    if sidecar is None:
        return None, None, None

    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None, None

    taken_ts = lat = lon = None
    ts = data.get("photoTakenTime", {}).get("timestamp")
    if ts:
        try:
            taken_ts = float(ts)
        except (TypeError, ValueError):
            pass

    geo = data.get("geoData") or data.get("geoDataExif") or {}
    g_lat, g_lon = geo.get("latitude"), geo.get("longitude")
    if g_lat and g_lon and (abs(g_lat) > 1e-6 or abs(g_lon) > 1e-6):
        lat, lon = g_lat, g_lon

    return taken_ts, lat, lon


def build_index(
    root: Path,
    cache_path: Path,
    rebuild: bool = False,
    progress_cb=None,
    max_workers: int | None = None,
) -> list[PhotoEntry]:
    """Walks `root` for image files and returns their metadata, reusing
    `cache_path` (a JSON file) for any file whose size/mtime hasn't changed.
    Uncached files are processed concurrently (I/O-bound: file opens + EXIF
    header reads), since this can otherwise be the slow part of a first run
    against a large library."""

    cached: dict[str, dict] = {}
    if not rebuild and cache_path.is_file():
        try:
            cached = {e["path"]: e for e in json.loads(cache_path.read_text(encoding="utf-8"))}
        except (json.JSONDecodeError, OSError):
            cached = {}

    all_files = [
        Path(dirpath) / name
        for dirpath, _dirnames, filenames in os.walk(root)
        for name in filenames
        if Path(name).suffix.lower() in IMAGE_EXTENSIONS
    ]
    total = len(all_files)

    entries: list[PhotoEntry] = []
    to_process: list[tuple[Path, os.stat_result]] = []
    for path in all_files:
        try:
            stat = path.stat()
        except OSError:
            continue
        prior = cached.get(str(path))
        if prior and "width" in prior and prior["mtime"] == stat.st_mtime and prior["size"] == stat.st_size:
            entries.append(PhotoEntry(**prior))
        else:
            to_process.append((path, stat))

    if progress_cb and entries:
        progress_cb(len(entries), total)

    json_title_index_cache: dict[Path, dict[str, Path]] = {}

    def extract(path: Path, stat: os.stat_result) -> PhotoEntry:
        parent = path.parent
        title_index = json_title_index_cache.get(parent)
        if title_index is None:
            title_index = _load_json_title_index(parent)
            json_title_index_cache[parent] = title_index  # dict assignment is GIL-atomic; a rare duplicate load across threads is harmless

        taken_ts, lat, lon = _takeout_metadata(path, title_index)

        if taken_ts is None or lat is None:
            exif_ts, exif_lat, exif_lon = _exif_metadata(path)
            taken_ts = taken_ts or exif_ts
            lat = lat if lat is not None else exif_lat
            lon = lon if lon is not None else exif_lon

        if taken_ts is None:
            taken_ts = stat.st_mtime

        width, height = _image_dimensions(path)

        return PhotoEntry(
            path=str(path), mtime=stat.st_mtime, size=stat.st_size,
            taken_ts=taken_ts, lat=lat, lon=lon, width=width, height=height,
        )

    if to_process:
        workers = max_workers or min(32, (os.cpu_count() or 4) * 4)
        done_lock = threading.Lock()
        done = len(entries)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(extract, path, stat) for path, stat in to_process]
            for future in as_completed(futures):
                try:
                    entries.append(future.result())
                except Exception:
                    pass
                if progress_cb:
                    with done_lock:
                        done += 1
                        progress_cb(done, total)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps([asdict(e) for e in entries]), encoding="utf-8")

    return entries
