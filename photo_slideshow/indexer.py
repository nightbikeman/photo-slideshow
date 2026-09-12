"""Scans a Google Takeout export (or any local photo folder) and builds an
index of (path, taken time, GPS coordinates), caching results on disk so
repeat launches skip re-reading EXIF/JSON for unchanged files."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import cv2

    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False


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
    display_path: str | None = None  # for videos: the extracted still-frame thumbnail; None means use `path`
    is_video: bool = False
    date_is_guess: bool = False  # True when neither Takeout JSON nor EXIF had a date, so file mtime was used instead
    duration_seconds: float | None = None  # videos only, best-effort
    exif_orientation: int = 1  # raw EXIF tag (1-8, 1 = normal); photos only

    @property
    def taken_dt(self) -> datetime | None:
        return datetime.fromtimestamp(self.taken_ts) if self.taken_ts else None

    @property
    def display_source(self) -> str:
        """The actual image file to render: a video's extracted
        still-frame thumbnail if it has one, else the entry's own path."""
        return self.display_path or self.path


def _rational_to_deg(value) -> float:
    d, m, s = value
    return float(d) + float(m) / 60.0 + float(s) / 3600.0


def _is_excluded(name: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return False
    lname = name.lower()
    return any(fnmatch.fnmatch(lname, pattern.lower()) for pattern in patterns)


def _image_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None, None


def _exif_orientation(path: Path) -> int:
    """Raw EXIF orientation tag (1-8, 1 = normal/no correction needed).
    Neither this module's own `_image_dimensions` nor app.py's
    `load_pixmap` (which auto-rotates for on-screen display) expose this,
    so anything that needs to map coordinates from the raw file's pixel
    space onto what's actually displayed - e.g. inference.py's live face
    detection boxes - needs to correct for it independently, using this."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            return exif.get(274, 1) if exif else 1
    except Exception:
        return 1


def _extract_video_still(path: Path, thumb_dir: Path) -> tuple[int | None, int | None, str | None]:
    """Extracts a frame ~10% into the video as a JPEG under `thumb_dir`
    (reused across runs, like the index cache), returning its dimensions
    and path. Returns (None, None, None) if extraction fails."""
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumb_dir / (hashlib.sha1(str(path).encode()).hexdigest() + ".jpg")

    if thumb_path.is_file():
        dims = _image_dimensions(thumb_path)
        if dims != (None, None):
            return dims[0], dims[1], str(thumb_path)

    try:
        cap = cv2.VideoCapture(str(path))
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        target_frame = int(frame_count * 0.1) if frame_count > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        cap.release()
        if not ok:
            return None, None, None
        cv2.imwrite(str(thumb_path), frame)
        height, width = frame.shape[:2]
        return width, height, str(thumb_path)
    except Exception:
        return None, None, None


def _video_duration(path: Path) -> float | None:
    """Reads container metadata (fps + frame count) to compute a video's
    duration without decoding any frames. Called unconditionally alongside
    `_extract_video_still`, since that function's thumb-cache-hit path
    returns without ever opening the video and so can't supply this."""
    try:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps > 0 and frame_count > 0:
            return frame_count / fps
    except Exception:
        pass
    return None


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


def _format_exif_value(value) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace").strip("\x00").strip()
    else:
        text = str(value)
    return text if len(text) <= 200 else text[:200] + "…"


def read_exif_dump(path: str) -> list[tuple[str, str]]:
    """Best-effort, human-readable dump of every EXIF tag in an image, read
    on demand for the "show EXIF" inspection overlay - not used during
    normal indexing, so it's fine that this re-opens the file."""
    rows: list[tuple[str, str]] = []
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return rows

            sub_ifd_tags = {ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo}
            for tag_id, value in exif.items():
                if tag_id in sub_ifd_tags:
                    continue
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                rows.append((name, _format_exif_value(value)))

            for tag_id, value in exif.get_ifd(ExifTags.IFD.Exif).items():
                name = ExifTags.TAGS.get(tag_id, f"Exif:{tag_id}")
                rows.append((name, _format_exif_value(value)))

            for tag_id, value in exif.get_ifd(ExifTags.IFD.GPSInfo).items():
                name = ExifTags.GPSTAGS.get(tag_id, f"GPS:{tag_id}")
                rows.append((f"GPS {name}", _format_exif_value(value)))
    except Exception:
        pass
    return rows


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


def thin_bursts(entries: list[PhotoEntry], min_gap_seconds: float) -> list[PhotoEntry]:
    """Caps how many photos from a single rapid-fire burst or time-lapse make
    it into the slideshow, keeping roughly one photo every `min_gap_seconds`
    within any run of photos taken closer together than that. Without this,
    a single GoPro time-lapse (one frame every ~1s for 90 minutes) can end
    up as ~10% of the whole library, dominating the random shuffle even
    though it's really just one event.

    Only applied to photos with a real captured timestamp: entries whose
    date was guessed from file mtime (`date_is_guess`) often share one fake
    timestamp across thousands of unrelated photos (e.g. a bulk import/copy
    that stamped them all at once), and thinning by that time would wrongly
    drop real distinct photos instead of collapsing a genuine burst.
    `min_gap_seconds <= 0` disables thinning entirely."""
    if min_gap_seconds <= 0:
        return entries

    timed = sorted(
        (e for e in entries if e.taken_ts is not None and not e.date_is_guess),
        key=lambda e: e.taken_ts,
    )
    keep_ids = {id(e) for e in entries if e.date_is_guess or e.taken_ts is None}
    last_kept_ts = None
    for e in timed:
        if last_kept_ts is None or e.taken_ts - last_kept_ts >= min_gap_seconds:
            keep_ids.add(id(e))
            last_kept_ts = e.taken_ts

    return [e for e in entries if id(e) in keep_ids]


def filter_by_min_size(entries: list[PhotoEntry], min_size: int) -> list[PhotoEntry]:
    """Drops entries smaller than `min_size` pixels on their shortest side.
    Entries with unknown dimensions are kept (better to show them than to
    silently drop something we couldn't measure). `min_size <= 0` disables
    filtering entirely."""
    if min_size <= 0:
        return entries
    return [
        e for e in entries
        if e.width is None or e.height is None or min(e.width, e.height) >= min_size
    ]


def build_index(
    root: Path,
    cache_path: Path,
    rebuild: bool = False,
    progress_cb=None,
    max_workers: int | None = None,
    exclude_patterns: list[str] | None = None,
    thumb_cache_dir: Path | None = None,
) -> list[PhotoEntry]:
    """Walks `root` for image (and, if OpenCV is installed and
    `thumb_cache_dir` given, video) files and returns their metadata,
    reusing `cache_path` (a JSON file) for any file whose size/mtime hasn't
    changed. Uncached files are processed concurrently (I/O-bound: file
    opens + EXIF header reads), since this can otherwise be the slow part
    of a first run against a large library. Directories/files matching
    `exclude_patterns` (fnmatch globs against the bare name) are skipped
    entirely, without descending into excluded directories."""

    cached: dict[str, dict] = {}
    if not rebuild and cache_path.is_file():
        try:
            cached = {e["path"]: e for e in json.loads(cache_path.read_text(encoding="utf-8"))}
        except (json.JSONDecodeError, OSError):
            cached = {}

    handle_video = _HAVE_CV2 and thumb_cache_dir is not None
    scan_extensions = IMAGE_EXTENSIONS | (VIDEO_EXTENSIONS if handle_video else set())

    all_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not _is_excluded(d, exclude_patterns)]
        for name in filenames:
            if _is_excluded(name, exclude_patterns):
                continue
            if Path(name).suffix.lower() in scan_extensions:
                all_files.append(Path(dirpath) / name)
    total = len(all_files)

    def stat_one(path: Path) -> tuple[Path, os.stat_result | None]:
        try:
            return path, path.stat()
        except OSError:
            return path, None

    entries: list[PhotoEntry] = []
    to_process: list[tuple[Path, os.stat_result]] = []
    stat_workers = max_workers or min(32, (os.cpu_count() or 4) * 4)
    checked = 0
    with ThreadPoolExecutor(max_workers=stat_workers) as executor:
        # stat() is cheap on local disk but round-trips over a network
        # filesystem (NFS, etc.), so this pass is worth parallelizing too,
        # not just the EXIF/JSON extraction below - it runs on every
        # launch, cache hit or not.
        for path, stat in executor.map(stat_one, all_files):
            if progress_cb:
                checked += 1
                progress_cb(checked, total)
            if stat is None:
                continue
            prior = cached.get(str(path))
            if (
                prior
                and "width" in prior
                and "is_video" in prior
                and "date_is_guess" in prior
                and "duration_seconds" in prior
                and "exif_orientation" in prior
                and prior["mtime"] == stat.st_mtime
                and prior["size"] == stat.st_size
            ):
                entries.append(PhotoEntry(**prior))
            else:
                to_process.append((path, stat))

    json_title_index_cache: dict[Path, dict[str, Path]] = {}

    def extract(path: Path, stat: os.stat_result) -> PhotoEntry:
        parent = path.parent
        title_index = json_title_index_cache.get(parent)
        if title_index is None:
            title_index = _load_json_title_index(parent)
            json_title_index_cache[parent] = title_index  # dict assignment is GIL-atomic; a rare duplicate load across threads is harmless

        is_video = path.suffix.lower() in VIDEO_EXTENSIONS

        taken_ts, lat, lon = _takeout_metadata(path, title_index)

        if not is_video and (taken_ts is None or lat is None):
            exif_ts, exif_lat, exif_lon = _exif_metadata(path)
            taken_ts = taken_ts or exif_ts
            lat = lat if lat is not None else exif_lat
            lon = lon if lon is not None else exif_lon

        date_is_guess = taken_ts is None
        if date_is_guess:
            taken_ts = stat.st_mtime

        if is_video:
            width, height, display_path = _extract_video_still(path, thumb_cache_dir)
            duration_seconds = _video_duration(path)
            exif_orientation = 1
        else:
            width, height = _image_dimensions(path)
            display_path = None
            duration_seconds = None
            exif_orientation = _exif_orientation(path)

        return PhotoEntry(
            path=str(path), mtime=stat.st_mtime, size=stat.st_size,
            taken_ts=taken_ts, lat=lat, lon=lon, width=width, height=height,
            display_path=display_path, is_video=is_video, date_is_guess=date_is_guess,
            duration_seconds=duration_seconds, exif_orientation=exif_orientation,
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
