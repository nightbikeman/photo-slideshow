"""Scans a Google Takeout export (or any local photo folder) and builds an
index of (path, taken time, GPS coordinates), caching results on disk so
repeat launches skip re-reading EXIF/JSON for unchanged files."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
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
    date_is_guess: bool = False  # True when neither Takeout JSON nor EXIF/QuickTime metadata had a date, so file mtime was used instead
    duration_seconds: float | None = None  # videos only, best-effort
    exif_orientation: int = 1  # raw EXIF tag (1-8, 1 = normal); photos only
    content_hash: str | None = None  # sha256 of the file's bytes, for cross-root dedup (see dedupe_entries)
    video_date_probed: bool = False  # videos only: ffprobe has been asked for a QuickTime creation date (see _quicktime_tags)
    video_location_probe_version: int = 0  # videos only: VIDEO_LOCATION_PROBE_VERSION last probed for a location tag, 0 = never (see _quicktime_tags)

    @property
    def taken_dt(self) -> datetime | None:
        return datetime.fromtimestamp(self.taken_ts) if self.taken_ts else None

    @property
    def display_source(self) -> str:
        """The actual image file to render: a video's extracted
        still-frame thumbnail if it has one, else the entry's own path."""
        return self.display_path or self.path


class Playlist:
    """Random order over a fixed set of entries. Reshuffles once exhausted,
    swapping to avoid repeating the same photo back-to-back across the
    reshuffle boundary."""

    def __init__(self, entries: list[PhotoEntry]):
        self._entries = entries
        self._order: list[PhotoEntry] = []
        self._pos = -1
        self._reshuffle()

    def _reshuffle(self):
        last = self._order[-1] if self._order else None
        new_order = self._entries[:]
        random.shuffle(new_order)
        if last is not None and new_order and new_order[0] is last and len(new_order) > 1:
            new_order[0], new_order[1] = new_order[1], new_order[0]
        self._order = new_order
        self._pos = -1

    def next(self) -> PhotoEntry:
        self._pos += 1
        if self._pos >= len(self._order):
            self._reshuffle()
            self._pos = 0
        return self._order[self._pos]

    def peek_next(self) -> PhotoEntry:
        peek_pos = self._pos + 1
        if peek_pos >= len(self._order):
            return self._order[0]
        return self._order[peek_pos]

    def remove(self, entry: PhotoEntry):
        """Drops `entry` (e.g. just hidden by the user) from both the fixed
        set and the current shuffle order, keeping `_pos` pointing at the
        same still-live entry it did before - so the very next `next()`
        call continues on rather than skipping or repeating one."""
        if entry in self._entries:
            self._entries.remove(entry)
        try:
            idx = self._order.index(entry)
        except ValueError:
            return
        del self._order[idx]
        if idx <= self._pos:
            self._pos -= 1


def build_relative_index(entries: list[PhotoEntry], root: Path | None) -> dict[str, PhotoEntry]:
    """Maps each entry's path, relative to `root`, back to the entry
    itself - used to translate an external service's relative photo paths
    (e.g. the classification service's /photos results) into local
    PhotoEntry objects when applying a category filter. Precomputed once
    (not per filter) since popular categories can match tens of thousands
    of entries. Empty when `root` is unset (e.g. in tests that don't
    exercise the filter)."""
    if root is None:
        return {}
    index: dict[str, PhotoEntry] = {}
    for entry in entries:
        try:
            index[str(Path(entry.path).relative_to(root))] = entry
        except ValueError:
            pass  # shouldn't happen - the indexer always walks under root - defensive only
    return index


def format_date(entry: PhotoEntry) -> str:
    """Human-readable date, with a trailing '*' when it's a guess (file
    mtime, because neither Takeout JSON nor EXIF/QuickTime metadata had a
    real date)."""
    if not entry.taken_dt:
        return ""
    date_str = f"{entry.taken_dt.strftime('%B')} {entry.taken_dt.day}, {entry.taken_dt.year}"
    return f"{date_str}*" if entry.date_is_guess else date_str


def _rational_to_deg(value) -> float:
    d, m, s = value
    return float(d) + float(m) / 60.0 + float(s) / 3600.0


def _is_excluded(name: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return False
    lname = name.lower()
    return any(fnmatch.fnmatch(lname, pattern.lower()) for pattern in patterns)


def _file_content_hash(path: Path, chunk_size: int = 1 << 20) -> str | None:
    """sha256 over the file's raw bytes, streamed in chunks so a multi-GB
    video never gets fully loaded into memory. Used by dedupe_entries to
    recognize the same file appearing under two different library roots
    (e.g. a Google Takeout export and an Immich library that both contain
    the same original). Best-effort: unreadable files just don't dedupe."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _image_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None, None


def exif_orientation(path: Path) -> int:
    """Raw EXIF orientation tag (1-8, 1 = normal/no correction needed).
    Neither this module's own `_image_dimensions` nor app.py's
    `load_pixmap` (which auto-rotates for on-screen display) expose this,
    so anything that needs to map coordinates from the raw file's pixel
    space onto what's actually displayed - e.g. inference.py's live face
    detection boxes, or resize_service.py's /render endpoint building a
    throwaway PhotoEntry with no pre-indexed orientation of its own -
    needs to correct for it independently, using this."""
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


# Bump whenever location-tag reading changes, so already-cached videos with
# no location get re-probed once (see build_index) - e.g. 2 = accept
# Android's non-zero-padded coordinates ("+51.4888-2.7597/"), 3 = the
# ffmpeg fallback in _video_format_tags.
VIDEO_LOCATION_PROBE_VERSION = 3
_ISO6709_RE = re.compile(r"^([+-])(\d+)(\.\d+)?([+-])(\d+)(\.\d+)?")
# Container tags holding an ISO 6709 location, in priority order - iPhones
# write the first, Android the other two.
_VIDEO_LOCATION_TAGS = ("com.apple.quicktime.location.ISO6709", "location", "location-eng")


def _iso6709_coordinate(sign: str, whole: str, frac: str | None, degree_digits: int) -> float | None:
    """One ISO 6709 coordinate - whole-part length says which form it's in:
    degrees, degrees+minutes, or degrees+minutes+seconds, the last
    component carrying any decimal fraction. Degrees may be shorter than
    the standard's zero-padded width - Android writes "-2.7597", not
    "-002.7597"."""
    extra = len(whole) - degree_digits
    if extra not in (2, 4) and extra > 0:
        return None
    last = float(whole[-2:] + (frac or "")) if extra > 0 else float(whole + (frac or ""))
    if extra <= 0:
        value = last
    elif extra == 2:
        value = int(whole[:degree_digits]) + last / 60
    else:
        value = int(whole[:degree_digits]) + int(whole[degree_digits:degree_digits + 2]) / 60 + last / 3600
    return -value if sign == "-" else value


def _parse_iso6709(value: str) -> tuple[float, float] | None:
    """Parses the leading latitude/longitude of an ISO 6709 string, e.g.
    "+36.1118-005.4991+144.647/" (altitude and the trailing "/" are
    ignored). None for anything unparseable, out of range, or 0,0 (same
    "no real location" posture as _takeout_metadata)."""
    m = _ISO6709_RE.match(value.strip())
    if not m:
        return None
    lat = _iso6709_coordinate(m.group(1), m.group(2), m.group(3), 2)
    lon = _iso6709_coordinate(m.group(4), m.group(5), m.group(6), 3)
    if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180:
        return None
    if abs(lat) <= 1e-6 and abs(lon) <= 1e-6:
        return None
    return lat, lon


_FFMPEG_METADATA_LINE_RE = re.compile(r"^    (\S.*?)\s*: (.*)$")


def _parse_ffmpeg_format_metadata(stderr: str) -> dict[str, str]:
    """The container-level tags from `ffmpeg -i`'s input summary: the
    first "  Metadata:" block, up to "  Duration:" - the per-stream blocks
    after that are indented deeper and ignored."""
    tags: dict[str, str] = {}
    in_block = False
    for line in stderr.splitlines():
        if line == "  Metadata:":
            in_block = True
            continue
        if in_block:
            m = _FFMPEG_METADATA_LINE_RE.match(line)
            if not m:
                break
            tags[m.group(1)] = m.group(2).strip()
    return tags


def _video_format_tags(path: Path) -> dict[str, str]:
    """A video's container tags via ffprobe (header only, no decoding),
    falling back to `ffmpeg -i` when ffprobe's output is cut short: on
    fedora's ffmpeg-free, the libopenh264 decoder can't open some H.264
    profiles, and ffprobe then gives up before printing anything useful
    (observed on old Android and iPhone videos), whereas `ffmpeg -i`
    still prints the input's metadata before erroring out."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_entries", "format_tags", str(path)],
            capture_output=True, text=True, errors="replace", timeout=10,
        )
        return json.loads(result.stdout).get("format", {}).get("tags", {})
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    if shutil.which("ffmpeg") is None:
        return {}
    try:
        result = subprocess.run(
            # errors="replace": tag values aren't always valid UTF-8 (seen on fedora's library)
            ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path)],
            capture_output=True, text=True, errors="replace", timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return _parse_ffmpeg_format_metadata(result.stderr)


def _quicktime_tags(path: Path) -> tuple[float | None, float | None, float | None, bool]:
    """Reads a video's capture date and location from its container tags
    (see _video_format_tags): `com.apple.quicktime.creationdate` (written by
    iPhones, e.g. "2023-06-27T18:19:25+0100" - local capture time with its
    UTC offset) and an ISO 6709 location (see _VIDEO_LOCATION_TAGS).
    Returns (taken_ts, lat, lon, probed): `probed` is False only when
    ffprobe isn't available at all, so the caller knows to try again on a
    later run rather than recording that this video has no such tags."""
    if shutil.which("ffprobe") is None:
        return None, None, None, False
    taken_ts = lat = lon = None
    tags = _video_format_tags(path)
    raw_date = tags.get("com.apple.quicktime.creationdate")
    if raw_date:
        try:
            taken_ts = datetime.fromisoformat(raw_date).timestamp()
        except ValueError:
            pass
    for tag in _VIDEO_LOCATION_TAGS:
        if tags.get(tag):
            coords = _parse_iso6709(tags[tag])
            if coords is not None:
                lat, lon = coords
                break
    return taken_ts, lat, lon, True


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
                if name == "MakerNote":
                    # A manufacturer-proprietary binary blob - format differs
                    # (and is largely undocumented) per camera maker, so a
                    # generic UTF-8 decode just produces an unreadable wall
                    # of replacement characters. Nothing useful to show here.
                    continue
                rows.append((name, _format_exif_value(value)))

            for tag_id, value in exif.get_ifd(ExifTags.IFD.GPSInfo).items():
                name = ExifTags.GPSTAGS.get(tag_id, f"GPS:{tag_id}")
                rows.append((f"GPS {name}", _format_exif_value(value)))
    except Exception:
        pass
    return rows


def _parse_frame_rate(value: str | None) -> float | None:
    """ffprobe reports frame rates as a "num/den" string (e.g. "30000/1001")
    rather than a plain float."""
    if not value:
        return None
    try:
        num, _, den = value.partition("/")
        return float(num) / float(den) if den else float(num)
    except (ValueError, ZeroDivisionError):
        return None


def read_video_metadata_dump(path: str) -> list[tuple[str, str]]:
    """Best-effort, human-readable dump of a video's container and stream
    metadata via ffprobe, for the "show info" inspection overlay - the video
    counterpart to `read_exif_dump`. ffprobe only reads headers (no frame
    decoding), so unlike actually playing the video this is safe to run even
    on hardware where video *playback* is flaky (see
    VIDEO_BURST_DEBOUNCE_MS). Returns [] if ffprobe isn't installed, isn't
    on PATH, or the probe fails for any reason."""
    if shutil.which("ffprobe") is None:
        return []
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return []
        data = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []

    rows: list[tuple[str, str]] = []
    fmt = data.get("format", {})
    if fmt.get("format_long_name"):
        rows.append(("Container", fmt["format_long_name"]))
    try:
        if fmt.get("duration"):
            rows.append(("Duration", f"{float(fmt['duration']):.1f}s"))
    except ValueError:
        pass
    try:
        if fmt.get("size"):
            rows.append(("File size", f"{int(fmt['size']) / 1_000_000:.1f} MB"))
    except ValueError:
        pass
    try:
        if fmt.get("bit_rate"):
            rows.append(("Bit rate", f"{int(fmt['bit_rate']) / 1000:.0f} kb/s"))
    except ValueError:
        pass
    for name, value in (fmt.get("tags") or {}).items():
        rows.append((f"Format tag {name}", _format_exif_value(value)))

    for stream in data.get("streams", []):
        kind = stream.get("codec_type", "stream")
        prefix = f"{kind.capitalize()} #{stream.get('index')}"
        if stream.get("codec_long_name"):
            rows.append((f"{prefix} codec", stream["codec_long_name"]))
        if kind == "video":
            if stream.get("width") and stream.get("height"):
                rows.append((f"{prefix} resolution", f"{stream['width']}x{stream['height']}"))
            fps = _parse_frame_rate(stream.get("r_frame_rate"))
            if fps:
                rows.append((f"{prefix} frame rate", f"{fps:.2f} fps"))
            for side_data in stream.get("side_data_list") or []:
                if "rotation" in side_data:
                    rows.append((f"{prefix} rotation", f"{side_data['rotation']}°"))
        elif kind == "audio":
            if stream.get("sample_rate"):
                rows.append((f"{prefix} sample rate", f"{stream['sample_rate']} Hz"))
            if stream.get("channels"):
                rows.append((f"{prefix} channels", str(stream["channels"])))
        for name, value in (stream.get("tags") or {}).items():
            rows.append((f"{prefix} tag {name}", _format_exif_value(value)))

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


TIMELAPSE_RUN_GAP_SECONDS = 120.0  # photos closer together than this belong to the same run
TIMELAPSE_MIN_RUN = 30  # shorter runs are never treated as time-lapses
TIMELAPSE_MIN_REGULARITY = 0.8  # fraction of a run's gaps within ±20% of its median gap


def _run_regularity(run: list[PhotoEntry]) -> float:
    gaps = sorted(b.taken_ts - a.taken_ts for a, b in zip(run, run[1:]))
    median = gaps[len(gaps) // 2]
    tolerance = max(1.0, 0.2 * median)
    return sum(1 for g in gaps if abs(g - median) <= tolerance) / len(gaps)


def cap_timelapses(entries: list[PhotoEntry], max_frames: int) -> list[PhotoEntry]:
    """Keeps at most `max_frames` evenly spaced frames (first and last
    included) from each time-lapse, so one is a single event in the shuffle
    rather than hundreds of near-identical slides. thin_bursts only limits
    density - a 90-minute 1fps GoPro time-lapse still leaves ~1000 frames
    after it, and one shot every 10s+ isn't touched at all.

    A time-lapse is a run of at least TIMELAPSE_MIN_RUN photos, each within
    TIMELAPSE_RUN_GAP_SECONDS of the previous, whose gaps are near-constant
    (TIMELAPSE_MIN_REGULARITY). The regularity check is what spares busy
    ordinary sessions (a party, a day out): their gaps vary widely, while an
    intervalometer's don't - on the real library, time-lapses scored 0.93+
    and the busiest ordinary sessions 0.35 or less. Like thin_bursts, only
    photos with a real captured timestamp are considered. `max_frames <= 0`
    disables capping entirely."""
    if max_frames <= 0:
        return entries

    timed = sorted(
        (e for e in entries if e.taken_ts is not None and not e.date_is_guess),
        key=lambda e: e.taken_ts,
    )
    runs: list[list[PhotoEntry]] = []
    for e in timed:
        if runs and e.taken_ts - runs[-1][-1].taken_ts <= TIMELAPSE_RUN_GAP_SECONDS:
            runs[-1].append(e)
        else:
            runs.append([e])

    drop_ids: set[int] = set()
    for run in runs:
        if len(run) < TIMELAPSE_MIN_RUN or len(run) <= max_frames or _run_regularity(run) < TIMELAPSE_MIN_REGULARITY:
            continue
        if max_frames == 1:
            keep = {0}
        else:
            keep = {round(i * (len(run) - 1) / (max_frames - 1)) for i in range(max_frames)}
        drop_ids |= {id(e) for i, e in enumerate(run) if i not in keep}

    return [e for e in entries if id(e) not in drop_ids]


def dedupe_entries(entries_by_root: list[tuple[str | None, list[PhotoEntry]]]) -> list[tuple[str | None, PhotoEntry]]:
    """Merges entries from multiple library roots (priority = list order,
    first wins) into one list, dropping an entry if a
    higher-priority root already has a file with the same `content_hash`
    (e.g. the same photo present in both an Immich library and an older
    Google Takeout export). Entries with no hash (unreadable file) always
    pass through unchanged - never falsely deduped. Only *cross-root*
    collisions are collapsed; two identical files within the same root are
    left exactly as they are today, since that's unrelated, pre-existing
    behavior this feature isn't meant to start changing."""
    claimed: set[str] = set()
    merged: list[tuple[str, PhotoEntry]] = []
    for root_name, entries in entries_by_root:
        # Collected separately from `claimed` and merged in only after this
        # root is done, so two entries sharing a hash *within* this same
        # root don't suppress each other - only a hash already claimed by a
        # strictly higher-priority (earlier) root does.
        this_root_hashes: set[str] = set()
        for entry in entries:
            if entry.content_hash is not None and entry.content_hash in claimed:
                continue
            merged.append((root_name, entry))
            if entry.content_hash is not None:
                this_root_hashes.add(entry.content_hash)
        claimed |= this_root_hashes
    return merged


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


_ENTRY_FIELDS = {f.name for f in fields(PhotoEntry)}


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
    needs_video_tags: list[PhotoEntry] = []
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
            if stat is None or stat.st_size == 0:
                # A 0-byte file (observed in the wild: old GoPro/camcorder
                # imports truncated by a failed transfer years ago) can
                # never be decoded - indexing it anyway just means it gets
                # shuffled into the playlist someday and fails to render.
                continue
            prior = cached.get(str(path))
            if (
                prior
                and "width" in prior
                and "is_video" in prior
                and "date_is_guess" in prior
                and "duration_seconds" in prior
                and "exif_orientation" in prior
                and "content_hash" in prior
                and prior["mtime"] == stat.st_mtime
                and prior["size"] == stat.st_size
            ):
                # Unknown keys dropped (e.g. a field a newer/older version
                # removed), same as resize_client.entry_from_dict.
                entry = PhotoEntry(**{k: v for k, v in prior.items() if k in _ENTRY_FIELDS})
                entries.append(entry)
                if entry.is_video and (
                    (entry.date_is_guess and not entry.video_date_probed)
                    or (entry.lat is None and entry.video_location_probe_version < VIDEO_LOCATION_PROBE_VERSION)
                ):
                    needs_video_tags.append(entry)
            else:
                to_process.append((path, stat))

    if needs_video_tags:
        # Videos cached before QuickTime dates/locations were read (or while
        # ffprobe was missing) may still carry an mtime guess and/or no
        # location - probe just their container tags rather than fully
        # reprocessing (re-hashing) them, filling only what's missing.
        def probe_video_tags(entry: PhotoEntry):
            # One bad file must never fail the whole index build (unlike
            # extract() below, nothing catches per-entry errors here).
            try:
                ts, lat, lon, probed = _quicktime_tags(Path(entry.path))
            except Exception:
                return
            entry.video_date_probed = probed
            if probed:
                entry.video_location_probe_version = VIDEO_LOCATION_PROBE_VERSION
            if ts is not None and entry.date_is_guess:
                entry.taken_ts, entry.date_is_guess = ts, False
            if lat is not None and entry.lat is None:
                entry.lat, entry.lon = lat, lon

        with ThreadPoolExecutor(max_workers=stat_workers) as executor:
            list(executor.map(probe_video_tags, needs_video_tags))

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

        video_tags_probed = False
        if is_video and (taken_ts is None or lat is None):
            # A Takeout sidecar's values win, same as for photos above.
            qt_ts, qt_lat, qt_lon, video_tags_probed = _quicktime_tags(path)
            taken_ts = taken_ts or qt_ts
            if lat is None:
                lat, lon = qt_lat, qt_lon

        date_is_guess = taken_ts is None
        if date_is_guess:
            taken_ts = stat.st_mtime

        if is_video:
            width, height, display_path = _extract_video_still(path, thumb_cache_dir)
            duration_seconds = _video_duration(path)
            orientation = 1
        else:
            width, height = _image_dimensions(path)
            display_path = None
            duration_seconds = None
            orientation = exif_orientation(path)

        content_hash = _file_content_hash(path)

        return PhotoEntry(
            path=str(path), mtime=stat.st_mtime, size=stat.st_size,
            taken_ts=taken_ts, lat=lat, lon=lon, width=width, height=height,
            display_path=display_path, is_video=is_video, date_is_guess=date_is_guess,
            duration_seconds=duration_seconds, exif_orientation=orientation,
            content_hash=content_hash,
            video_date_probed=video_tags_probed,
            video_location_probe_version=VIDEO_LOCATION_PROBE_VERSION if video_tags_probed else 0,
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
