import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import piexif
import pytest
from PIL import Image

from photo_slideshow import indexer
from photo_slideshow.indexer import (
    PhotoEntry,
    build_index,
    cap_timelapses,
    dedupe_entries,
    filter_by_min_size,
    read_exif_dump,
    thin_bursts,
)

try:
    import cv2
    import numpy as np

    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


def _by_name(entries: list[PhotoEntry], name: str) -> PhotoEntry:
    return next(e for e in entries if Path(e.path).name == name)


def test_exif_extraction(tmp_photo_dir, tmp_path):
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    entry = _by_name(entries, "IMG_0001.jpg")

    assert entry.taken_dt.isoformat() == "2018-05-20T14:30:00"
    assert entry.lat == pytest.approx(48.858, abs=1e-3)
    assert entry.lon == pytest.approx(2.351, abs=1e-3)
    assert (entry.width, entry.height) == (800, 600)
    assert entry.date_is_guess is False


def test_takeout_json_extraction(tmp_photo_dir, tmp_path):
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    entry = _by_name(entries, "IMG_0002.jpg")

    assert entry.taken_ts == 1500000000.0
    assert entry.lat == 35.6812
    assert entry.lon == 139.7671
    assert (entry.width, entry.height) == (640, 480)
    assert entry.date_is_guess is False


def test_no_metadata_falls_back_to_mtime(tmp_photo_dir, tmp_path):
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    entry = _by_name(entries, "IMG_0003.jpg")

    mtime = (tmp_photo_dir / "IMG_0003.jpg").stat().st_mtime
    assert entry.taken_ts == pytest.approx(mtime, abs=1.0)
    assert entry.lat is None and entry.lon is None
    assert (entry.width, entry.height) == (400, 300)
    assert entry.date_is_guess is True


def test_cache_reuse_skips_reprocessing(tmp_photo_dir, tmp_path):
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True)

    with patch.object(indexer, "_exif_metadata", wraps=indexer._exif_metadata) as spy:
        entries = build_index(tmp_photo_dir, cache_path, rebuild=False)
        assert spy.call_count == 0
    assert len(entries) == 3


def test_cache_schema_upgrade_reprocesses(tmp_photo_dir, tmp_path):
    """A cache written before `width`/`is_video` existed should be
    transparently reprocessed, not trusted as-is (regression test for the
    auto-upgrade mechanism used when PhotoEntry gained new fields)."""
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True)

    old_schema = json.loads(cache_path.read_text())
    for entry in old_schema:
        del entry["width"], entry["height"], entry["display_path"], entry["is_video"], entry["date_is_guess"]
    cache_path.write_text(json.dumps(old_schema))

    entries = build_index(tmp_photo_dir, cache_path, rebuild=False)
    assert all(e.width is not None for e in entries)


def test_exif_orientation_extracted(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    p = root / "rotated.jpg"
    Image.new("RGB", (100, 50)).save(p, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}}))

    entries = build_index(root, tmp_path / "cache.json", rebuild=True)
    assert entries[0].exif_orientation == 6


def test_exif_orientation_defaults_to_normal_without_a_tag(tmp_photo_dir, tmp_path):
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    entry = _by_name(entries, "IMG_0003.jpg")  # no EXIF at all in this fixture
    assert entry.exif_orientation == 1


def test_read_exif_dump_omits_makernote(tmp_path):
    """MakerNote is a manufacturer-proprietary binary blob (format differs,
    largely undocumented, per camera maker) - decoding it as UTF-8 just
    produces an unreadable wall of replacement characters, so it's dropped
    entirely rather than shown as noise in the EXIF inspection overlay."""
    p = tmp_path / "photo.jpg"
    Image.new("RGB", (100, 50)).save(
        p,
        exif=piexif.dump({
            "0th": {piexif.ImageIFD.Make: b"TestCam"},
            "Exif": {piexif.ExifIFD.MakerNote: bytes(range(256)) * 4},
        }),
    )

    rows = read_exif_dump(str(p))

    names = [name for name, _value in rows]
    assert "MakerNote" not in names
    assert "Make" in names


def test_cache_schema_upgrade_backfills_exif_orientation(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    p = root / "rotated.jpg"
    Image.new("RGB", (100, 50)).save(p, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}}))
    cache_path = tmp_path / "cache.json"
    build_index(root, cache_path, rebuild=True)

    old_schema = json.loads(cache_path.read_text())
    for entry in old_schema:
        del entry["exif_orientation"]
    cache_path.write_text(json.dumps(old_schema))

    entries = build_index(root, cache_path, rebuild=False)
    assert entries[0].exif_orientation == 6


def test_content_hash_is_populated_and_stable_across_rebuilds(tmp_photo_dir, tmp_path):
    first = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    second = build_index(tmp_photo_dir, tmp_path / "cache2.json", rebuild=True)

    entry1 = _by_name(first, "IMG_0001.jpg")
    entry2 = _by_name(second, "IMG_0001.jpg")
    assert entry1.content_hash is not None
    assert entry1.content_hash == entry2.content_hash

    # A genuinely different file gets a different hash.
    other = _by_name(first, "IMG_0002.jpg")
    assert other.content_hash != entry1.content_hash


def test_content_hash_is_none_for_an_unreadable_file(tmp_path):
    assert indexer._file_content_hash(tmp_path / "no" / "such" / "file.jpg") is None


def test_content_hash_cache_hit_avoids_rehashing(tmp_photo_dir, tmp_path):
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True)

    with patch.object(indexer, "_file_content_hash", wraps=indexer._file_content_hash) as spy:
        entries = build_index(tmp_photo_dir, cache_path, rebuild=False)
        assert spy.call_count == 0
    assert all(e.content_hash is not None for e in entries)


def test_cache_schema_upgrade_backfills_content_hash(tmp_photo_dir, tmp_path):
    """A cache written before `content_hash` existed should be transparently
    reprocessed for it, the same auto-upgrade mechanism already used for
    every other field PhotoEntry has gained over time."""
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True)

    old_schema = json.loads(cache_path.read_text())
    for entry in old_schema:
        del entry["content_hash"]
    cache_path.write_text(json.dumps(old_schema))

    entries = build_index(tmp_photo_dir, cache_path, rebuild=False)
    assert all(e.content_hash is not None for e in entries)


def test_min_size_filtering(tmp_photo_dir, tmp_path):
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)

    assert {Path(e.path).name for e in filter_by_min_size(entries, 0)} == {
        "IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg",
    }
    assert {Path(e.path).name for e in filter_by_min_size(entries, 500)} == {"IMG_0001.jpg"}
    assert filter_by_min_size(entries, 900) == []


def _entry(name: str, taken_ts: float, date_is_guess: bool = False) -> PhotoEntry:
    return PhotoEntry(
        path=name, mtime=taken_ts, size=1, taken_ts=taken_ts,
        lat=None, lon=None, date_is_guess=date_is_guess,
    )


def test_thin_bursts_keeps_one_per_gap_within_a_rapid_sequence():
    # 10 photos one second apart: a time-lapse, not a normal photo session.
    burst = [_entry(f"burst{i}.jpg", 1000.0 + i) for i in range(10)]
    thinned = thin_bursts(burst, min_gap_seconds=3.0)

    kept_ts = sorted(e.taken_ts for e in thinned)
    assert kept_ts == [1000.0, 1003.0, 1006.0, 1009.0]


def test_thin_bursts_leaves_normally_spaced_photos_alone():
    spaced = [_entry(f"photo{i}.jpg", 1000.0 + i * 60) for i in range(5)]
    assert thin_bursts(spaced, min_gap_seconds=20.0) == spaced


def test_thin_bursts_ignores_guessed_dates():
    # Photos with no real EXIF/Takeout date often share one fake mtime from
    # a bulk import - thinning by that would wrongly drop real, distinct
    # photos instead of collapsing a genuine burst.
    guessed = [_entry(f"import{i}.jpg", 5000.0, date_is_guess=True) for i in range(50)]
    assert thin_bursts(guessed, min_gap_seconds=3.0) == guessed


def test_thin_bursts_disabled_at_zero():
    burst = [_entry(f"burst{i}.jpg", 1000.0 + i) for i in range(10)]
    assert thin_bursts(burst, min_gap_seconds=0) == burst


def _timelapse(prefix: str, start: float, count: int, gap: float) -> list[PhotoEntry]:
    return [_entry(f"{prefix}{i}.jpg", start + i * gap) for i in range(count)]


def test_cap_timelapses_keeps_evenly_spaced_frames_including_ends():
    lapse = _timelapse("lapse", 1000.0, 100, 10.0)
    capped = cap_timelapses(lapse, max_frames=5)

    assert [e.taken_ts for e in capped] == [1000.0, 1250.0, 1500.0, 1740.0, 1990.0]


def test_cap_timelapses_leaves_irregular_sessions_alone():
    # A busy ordinary session: 100 photos all within 2 minutes of each
    # other, but at wildly varying intervals - not an intervalometer.
    gaps = [2, 45, 7, 90, 15, 3, 60, 25, 110, 5]
    ts, session = 1000.0, []
    for i in range(100):
        session.append(_entry(f"party{i}.jpg", ts))
        ts += gaps[i % len(gaps)]
    assert cap_timelapses(session, max_frames=5) == session


def test_cap_timelapses_leaves_short_regular_runs_alone():
    short = _timelapse("short", 1000.0, 29, 10.0)
    assert cap_timelapses(short, max_frames=5) == short


def test_cap_timelapses_splits_runs_on_long_gaps():
    # Two separate time-lapses an hour apart are capped independently.
    first = _timelapse("a", 1000.0, 50, 10.0)
    second = _timelapse("b", 1000.0 + 3600, 50, 10.0)
    capped = cap_timelapses(first + second, max_frames=3)

    assert [Path(e.path).name for e in capped] == ["a0.jpg", "a24.jpg", "a49.jpg", "b0.jpg", "b24.jpg", "b49.jpg"]


def test_cap_timelapses_ignores_guessed_dates():
    guessed = [_entry(f"import{i}.jpg", 5000.0 + i * 10, date_is_guess=True) for i in range(100)]
    assert cap_timelapses(guessed, max_frames=5) == guessed


def test_cap_timelapses_preserves_input_order_and_other_entries():
    lapse = _timelapse("lapse", 1000.0, 40, 10.0)
    others = [_entry("old.jpg", 10.0), _entry("guess.jpg", 1005.0, date_is_guess=True)]
    mixed = [others[0]] + lapse[::-1] + [others[1]]
    capped = cap_timelapses(mixed, max_frames=2)

    assert [Path(e.path).name for e in capped] == ["old.jpg", "lapse39.jpg", "lapse0.jpg", "guess.jpg"]


def test_cap_timelapses_disabled_at_zero():
    lapse = _timelapse("lapse", 1000.0, 100, 10.0)
    assert cap_timelapses(lapse, max_frames=0) == lapse


def _hashed_entry(name: str, content_hash: str | None) -> PhotoEntry:
    return PhotoEntry(path=name, mtime=0, size=1, taken_ts=None, lat=None, lon=None, content_hash=content_hash)


def test_dedupe_entries_drops_lower_priority_duplicate():
    hi = [_hashed_entry("hi/a.jpg", "hash1")]
    lo = [_hashed_entry("lo/a.jpg", "hash1")]

    merged = dedupe_entries([("hi", hi), ("lo", lo)])

    assert [(name, e.path) for name, e in merged] == [("hi", "hi/a.jpg")]


def test_dedupe_entries_drops_duplicate_from_every_lower_priority_root():
    top = [_hashed_entry("top/a.jpg", "hash1")]
    mid = [_hashed_entry("mid/a.jpg", "hash1")]
    bottom = [_hashed_entry("bottom/a.jpg", "hash1")]

    merged = dedupe_entries([("top", top), ("mid", mid), ("bottom", bottom)])

    assert [(name, e.path) for name, e in merged] == [("top", "top/a.jpg")]


def test_dedupe_entries_keeps_non_colliding_entries_from_both_roots():
    hi = [_hashed_entry("hi/a.jpg", "hash1")]
    lo = [_hashed_entry("lo/b.jpg", "hash2")]

    merged = dedupe_entries([("hi", hi), ("lo", lo)])

    assert {(name, e.path) for name, e in merged} == {("hi", "hi/a.jpg"), ("lo", "lo/b.jpg")}


def test_dedupe_entries_never_collapses_entries_with_no_hash():
    hi = [_hashed_entry("hi/a.jpg", None)]
    lo = [_hashed_entry("lo/a.jpg", None)]

    merged = dedupe_entries([("hi", hi), ("lo", lo)])

    assert {(name, e.path) for name, e in merged} == {("hi", "hi/a.jpg"), ("lo", "lo/a.jpg")}


def test_dedupe_entries_leaves_same_root_duplicates_alone():
    """Scope check: only cross-root collisions are collapsed - duplicate
    hashes within one root are unrelated, pre-existing behavior this
    feature isn't meant to start changing."""
    hi = [_hashed_entry("hi/a.jpg", "hash1"), _hashed_entry("hi/a_copy.jpg", "hash1")]

    merged = dedupe_entries([("hi", hi)])

    assert {(name, e.path) for name, e in merged} == {("hi", "hi/a.jpg"), ("hi", "hi/a_copy.jpg")}


def test_zero_byte_files_are_skipped(tmp_photo_dir, tmp_path):
    (tmp_photo_dir / "corrupt.jpg").write_bytes(b"")
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    assert "corrupt.jpg" not in {Path(e.path).name for e in entries}
    assert len(entries) == 3  # the three real fixture photos, corrupt.jpg excluded


def test_file_corrupted_to_zero_bytes_after_caching_is_dropped_on_rebuild(tmp_photo_dir, tmp_path):
    """A file that was fine when first indexed but has since been truncated
    to 0 bytes (e.g. an interrupted copy) must not keep riding along in the
    cache just because its old entry still looks complete."""
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True)

    (tmp_photo_dir / "IMG_0001.jpg").write_bytes(b"")
    entries = build_index(tmp_photo_dir, cache_path, rebuild=False)

    assert "IMG_0001.jpg" not in {Path(e.path).name for e in entries}
    assert len(entries) == 2


def test_exclude_patterns_prune_directories(tmp_photo_dir, tmp_path, monkeypatch):
    trash_dir = tmp_photo_dir / "Trash"
    trash_dir.mkdir()
    (tmp_photo_dir / "IMG_0001.jpg").rename(trash_dir / "IMG_0001.jpg")
    (tmp_photo_dir / "IMG_0002.jpg.json").unlink()
    (tmp_photo_dir / "Screenshot_weird.jpg").write_bytes((tmp_photo_dir / "IMG_0003.jpg").read_bytes())

    stat_calls = []
    real_stat = Path.stat

    def spy_stat(self, *args, **kwargs):
        stat_calls.append(self)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", spy_stat)

    entries = build_index(
        tmp_photo_dir, tmp_path / "cache.json", rebuild=True,
        exclude_patterns=["Trash", "Screenshot*"],
    )

    names = {Path(e.path).name for e in entries}
    assert names == {"IMG_0002.jpg", "IMG_0003.jpg"}
    assert not any(p.name == "IMG_0001.jpg" for p in stat_calls), (
        "excluded directory should be pruned from os.walk, not just filtered after stat()"
    )


@pytest.mark.skipif(not HAVE_CV2, reason="opencv-python-headless not installed")
def test_video_still_extraction(tmp_photo_dir, tmp_path):
    video_path = tmp_photo_dir / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(20):
        writer.write(np.full((240, 320, 3), (i * 10) % 255, dtype=np.uint8))
    writer.release()

    thumbs = tmp_path / "thumbs"
    entries = build_index(
        tmp_photo_dir, tmp_path / "cache.json", rebuild=True, thumb_cache_dir=thumbs,
    )
    entry = _by_name(entries, "clip.mp4")

    assert entry.is_video is True
    assert entry.display_path is not None
    assert Path(entry.display_path).is_file()
    assert (entry.width, entry.height) == (320, 240)


def test_no_video_extension_scanned_without_cv2_or_thumb_dir(tmp_photo_dir, tmp_path):
    (tmp_photo_dir / "clip.mp4").write_bytes(b"not a real video")
    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True)
    assert "clip.mp4" not in {Path(e.path).name for e in entries}


def _write_video(path: Path, num_frames: int = 20, fps: int = 10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(num_frames):
        writer.write(np.full((240, 320, 3), (i * 10) % 255, dtype=np.uint8))
    writer.release()


@pytest.mark.skipif(not HAVE_CV2, reason="opencv-python-headless not installed")
def test_video_duration_captured(tmp_photo_dir, tmp_path):
    video_path = tmp_photo_dir / "clip.mp4"
    _write_video(video_path, num_frames=20, fps=10)

    entries = build_index(
        tmp_photo_dir, tmp_path / "cache.json", rebuild=True, thumb_cache_dir=tmp_path / "thumbs",
    )
    entry = _by_name(entries, "clip.mp4")

    assert entry.duration_seconds == pytest.approx(2.0, abs=0.5)


@pytest.mark.skipif(not HAVE_CV2, reason="opencv-python-headless not installed")
def test_video_duration_backfilled_when_missing_from_cache(tmp_photo_dir, tmp_path):
    """A cache written before `duration_seconds` existed should be
    reprocessed for that field alone - the thumbnail itself is still
    reused via _extract_video_still's own on-disk cache, so this doesn't
    force a full re-decode."""
    video_path = tmp_photo_dir / "clip.mp4"
    _write_video(video_path, num_frames=20, fps=10)

    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True, thumb_cache_dir=tmp_path / "thumbs")

    old_schema = json.loads(cache_path.read_text())
    for entry in old_schema:
        del entry["duration_seconds"]
    cache_path.write_text(json.dumps(old_schema))

    with patch.object(indexer, "_extract_video_still", wraps=indexer._extract_video_still) as spy:
        entries = build_index(
            tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs",
        )
        entry = _by_name(entries, "clip.mp4")
        assert entry.duration_seconds == pytest.approx(2.0, abs=0.5)
        spy.assert_called_once()  # reprocessed once for the missing field
        assert Path(entry.display_path).is_file()  # thumbnail cache-hit path was exercised, not a fresh decode


def test_video_duration_missing_file_returns_none():
    assert indexer._video_duration(Path("/no/such/video.mp4")) is None


# -- video metadata dump (ffprobe) ------------------------------------------

_FFPROBE_JSON = json.dumps({
    "format": {
        "format_long_name": "QuickTime / MOV",
        "duration": "12.345000",
        "size": "2048000",
        "bit_rate": "1327000",
        "tags": {"creation_time": "2024-05-20T14:30:00.000000Z"},
    },
    "streams": [
        {
            "index": 0, "codec_type": "video", "codec_long_name": "H.264",
            "width": 1920, "height": 1080, "r_frame_rate": "30000/1001",
            "side_data_list": [{"rotation": -90}],
        },
        {
            "index": 1, "codec_type": "audio", "codec_long_name": "AAC",
            "sample_rate": "44100", "channels": 2,
            "tags": {"language": "eng"},
        },
    ],
})


def test_read_video_metadata_dump_parses_ffprobe_output():
    with patch("photo_slideshow.indexer.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("photo_slideshow.indexer.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = _FFPROBE_JSON

        rows = dict(indexer.read_video_metadata_dump("/photos/clip.mov"))

    assert rows["Container"] == "QuickTime / MOV"
    assert rows["Duration"] == "12.3s"
    assert rows["File size"] == "2.0 MB"
    assert rows["Bit rate"] == "1327 kb/s"
    assert rows["Format tag creation_time"] == "2024-05-20T14:30:00.000000Z"
    assert rows["Video #0 codec"] == "H.264"
    assert rows["Video #0 resolution"] == "1920x1080"
    assert rows["Video #0 frame rate"] == "29.97 fps"
    assert rows["Video #0 rotation"] == "-90°"
    assert rows["Audio #1 codec"] == "AAC"
    assert rows["Audio #1 sample rate"] == "44100 Hz"
    assert rows["Audio #1 channels"] == "2"
    assert rows["Audio #1 tag language"] == "eng"


def test_read_video_metadata_dump_missing_ffprobe_returns_empty():
    with patch("photo_slideshow.indexer.shutil.which", return_value=None):
        assert indexer.read_video_metadata_dump("/photos/clip.mov") == []


def test_read_video_metadata_dump_ffprobe_failure_returns_empty():
    with patch("photo_slideshow.indexer.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("photo_slideshow.indexer.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 1
        mock_run.return_value.stdout = ""
        assert indexer.read_video_metadata_dump("/photos/clip.mov") == []


def test_read_video_metadata_dump_bad_json_returns_empty():
    with patch("photo_slideshow.indexer.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("photo_slideshow.indexer.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "not json"
        assert indexer.read_video_metadata_dump("/photos/clip.mov") == []


@pytest.mark.skipif(not HAVE_CV2, reason="opencv-python-headless not installed")
@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_read_video_metadata_dump_against_real_ffprobe(tmp_photo_dir):
    """End-to-end sanity check against a real ffprobe binary, skipped where
    one isn't installed (see the optional-dependencies note in README.md)."""
    video_path = tmp_photo_dir / "clip.mp4"
    _write_video(video_path, num_frames=20, fps=10)

    rows = dict(indexer.read_video_metadata_dump(str(video_path)))
    assert any("codec" in name.lower() for name in rows)
    assert rows.get("Video #0 resolution")


def _write_quicktime_dated_video(path: Path, creationdate: str | None = None, iso6709: str | None = None):
    """A video carrying iPhone-style `com.apple.quicktime.creationdate`
    and/or `com.apple.quicktime.location.ISO6709` tags - cv2's writer can't
    set container tags, so remux with ffmpeg."""
    plain = path.with_name("plain_" + path.name)
    _write_video(plain)
    metadata = []
    if creationdate:
        metadata += ["-metadata", f"com.apple.quicktime.creationdate={creationdate}"]
    if iso6709:
        metadata += ["-metadata", f"com.apple.quicktime.location.ISO6709={iso6709}"]
    subprocess.run(
        [
            "ffmpeg", "-v", "quiet", "-y", "-i", str(plain), "-c", "copy",
            "-movflags", "use_metadata_tags", *metadata, str(path),
        ],
        check=True,
    )
    plain.unlink()


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_date_from_quicktime_creationdate(tmp_photo_dir, tmp_path):
    _write_quicktime_dated_video(tmp_photo_dir / "IMG_0195.MP4", "2023-06-27T18:19:25+0100")

    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True, thumb_cache_dir=tmp_path / "thumbs")
    entry = _by_name(entries, "IMG_0195.MP4")

    assert entry.date_is_guess is False
    assert entry.taken_ts == datetime.fromisoformat("2023-06-27T17:19:25+00:00").timestamp()
    assert entry.video_date_probed is True


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_date_backfilled_for_cached_guess_without_full_reprocess(tmp_photo_dir, tmp_path):
    """A video cached with an mtime guess before QuickTime dates were read
    gets just that tag probed, not a full reprocess (re-hash etc.)."""
    _write_quicktime_dated_video(tmp_photo_dir / "IMG_0195.MP4", "2023-06-27T18:19:25+0100")
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True, thumb_cache_dir=tmp_path / "thumbs")

    old_cache = json.loads(cache_path.read_text())
    for entry in old_cache:
        if entry["is_video"]:
            entry["taken_ts"], entry["date_is_guess"] = entry["mtime"], True
            del entry["video_date_probed"]
    cache_path.write_text(json.dumps(old_cache))

    with patch.object(indexer, "_file_content_hash", wraps=indexer._file_content_hash) as spy:
        entries = build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
        assert spy.call_count == 0
    entry = _by_name(entries, "IMG_0195.MP4")
    assert entry.date_is_guess is False
    assert entry.taken_dt.year == 2023

    with patch.object(indexer, "_quicktime_tags") as probe:
        build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
        probe.assert_not_called()  # result was persisted, not re-probed every launch


def test_quicktime_tags_without_ffprobe_is_retried_later():
    with patch.object(indexer.shutil, "which", return_value=None):
        assert indexer._quicktime_tags(Path("/any.mp4")) == (None, None, None, False)


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_quicktime_tags_absent_tag(tmp_path):
    assert indexer._quicktime_tags(tmp_path / "missing.mp4") == (None, None, None, True)


# -- video location (ISO 6709 container tag) ---------------------------------

@pytest.mark.parametrize("value, expected", [
    ("+36.1118-005.4991+144.647/", (36.1118, -5.4991)),  # real iPhone tag (IMG_8993.MP4)
    ("-33.8688+151.2093/", (-33.8688, 151.2093)),
    ("+51.5074-000.1278/", (51.5074, -0.1278)),  # Android-style, no altitude
    ("+3606.708-00529.946/", (36.1118, -5.4991)),  # degrees + decimal minutes
    ("+360642.48-0052956.76/", (36.1118, -5.4991)),  # degrees, minutes + decimal seconds
    ("+51.4888-2.7597/", (51.4888, -2.7597)),  # real Pixel 7 tag - Android doesn't zero-pad
    ("+5.5+100.0/", (5.5, 100.0)),
])
def test_parse_iso6709(value, expected):
    lat, lon = indexer._parse_iso6709(value)
    assert lat == pytest.approx(expected[0], abs=1e-4)
    assert lon == pytest.approx(expected[1], abs=1e-4)


@pytest.mark.parametrize("value", ["", "garbage", "+00.0000+000.0000/", "+91.0+000.0/", "+10.0+181.0/", "+123.4+005.0/"])
def test_parse_iso6709_rejects_unusable(value):
    assert indexer._parse_iso6709(value) is None


def _fake_ffprobe(tags: dict):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=json.dumps({"format": {"tags": tags}}), stderr="")


def test_quicktime_tags_reads_iphone_date_and_location():
    tags = {  # verbatim from IMG_8993.MP4
        "com.apple.quicktime.location.ISO6709": "+36.1118-005.4991+144.647/",
        "com.apple.quicktime.creationdate": "2022-08-16T12:59:34+0200",
    }
    with patch.object(indexer.shutil, "which", return_value="/usr/bin/ffprobe"), \
            patch.object(indexer.subprocess, "run", return_value=_fake_ffprobe(tags)):
        taken_ts, lat, lon, probed = indexer._quicktime_tags(Path("/IMG_8993.MP4"))
    assert taken_ts == datetime.fromisoformat("2022-08-16T10:59:34+00:00").timestamp()
    assert (lat, lon) == pytest.approx((36.1118, -5.4991))
    assert probed is True


# Verbatim (trimmed) from fedora: ffprobe gives up on this file after the
# libopenh264 error, but ffmpeg -i still prints its metadata.
_FFMPEG_I_STDERR = """[libopenh264 @ 0x5631b604a180] Unable to create decoder
[mov,mp4,m4a,3gp,3g2,mj2 @ 0x5631b6049080] Failed to open codec in avformat_find_stream_info
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from '/home2/steve/Pictures/2019/08/17/VID_20190817_185013.mp4':
  Metadata:
    major_brand     : mp42
    compatible_brands: isommp42
    creation_time   : 2019-08-17T17:50:13.000000Z
    location        : +51.9290+001.2155/
    location-eng    : +51.9290+001.2155/
    com.apple.quicktime.creationdate: 2019-08-17T18:50:13+0100
  Duration: 00:00:33.73, start: 0.000000, bitrate: 15753 kb/s
  Stream #0:0[0x1](eng): Video: h264 (Constrained Baseline) (avc1 / 0x31637661), 1920x1080
    Metadata:
      location        : +00.0000+000.0000/
At least one output file must be specified
"""


def test_parse_ffmpeg_format_metadata_reads_only_the_container_block():
    tags = indexer._parse_ffmpeg_format_metadata(_FFMPEG_I_STDERR)
    assert tags["location"] == "+51.9290+001.2155/"
    assert tags["compatible_brands"] == "isommp42"
    assert tags["com.apple.quicktime.creationdate"] == "2019-08-17T18:50:13+0100"
    assert "handler_name" not in tags and len(tags) == 6


def test_quicktime_tags_falls_back_to_ffmpeg_when_ffprobe_output_is_cut_short():
    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 1, stdout="{\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=_FFMPEG_I_STDERR)

    with patch.object(indexer.shutil, "which", return_value="/usr/bin/ffprobe"), \
            patch.object(indexer.subprocess, "run", side_effect=fake_run):
        taken_ts, lat, lon, probed = indexer._quicktime_tags(Path("/VID_20190817_185013.mp4"))
    assert (lat, lon) == pytest.approx((51.9290, 1.2155))
    assert taken_ts == datetime.fromisoformat("2019-08-17T17:50:13+00:00").timestamp()
    assert probed is True


def test_quicktime_tags_tolerates_non_utf8_ffmpeg_output():
    """Real subprocess, so the decoding path is the real one - a fake
    ffmpeg emitting a non-UTF-8 byte (0xc1, as seen on fedora) in a tag."""
    stderr = _FFMPEG_I_STDERR.replace("mp42", "mp\udcc1").encode("utf-8", "surrogateescape")
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 1, stdout="{\n", stderr="")
        return real_run(["python3", "-c", f"import sys; sys.stderr.buffer.write({stderr!r})"], **kwargs)

    with patch.object(indexer.shutil, "which", return_value="/usr/bin/ffmpeg"), \
            patch.object(indexer.subprocess, "run", side_effect=fake_run):
        _, lat, lon, _ = indexer._quicktime_tags(Path("/bad-bytes.mp4"))
    assert (lat, lon) == pytest.approx((51.9290, 1.2155))


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_cached_video_probe_error_does_not_fail_the_index(tmp_photo_dir, tmp_path):
    _write_video(tmp_photo_dir / "clip.mp4")
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True, thumb_cache_dir=tmp_path / "thumbs")
    old_cache = json.loads(cache_path.read_text())
    for entry in old_cache:
        entry["video_location_probe_version"] = 0
    cache_path.write_text(json.dumps(old_cache))

    with patch.object(indexer, "_quicktime_tags", side_effect=UnicodeDecodeError("utf-8", b"\xc1", 0, 1, "bad")):
        entries = build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
    assert _by_name(entries, "clip.mp4").video_location_probe_version == 0  # left to retry next time


def test_quicktime_tags_reads_android_location_tag():
    with patch.object(indexer.shutil, "which", return_value="/usr/bin/ffprobe"), \
            patch.object(indexer.subprocess, "run", return_value=_fake_ffprobe({"location": "+51.5074-000.1278/"})):
        taken_ts, lat, lon, _ = indexer._quicktime_tags(Path("/VID_0001.mp4"))
    assert taken_ts is None
    assert (lat, lon) == pytest.approx((51.5074, -0.1278))


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_location_from_iso6709_tag(tmp_photo_dir, tmp_path):
    _write_quicktime_dated_video(tmp_photo_dir / "IMG_8993.MP4", iso6709="+36.1118-005.4991+144.647/")

    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True, thumb_cache_dir=tmp_path / "thumbs")
    entry = _by_name(entries, "IMG_8993.MP4")

    assert (entry.lat, entry.lon) == pytest.approx((36.1118, -5.4991))
    assert entry.video_location_probe_version == indexer.VIDEO_LOCATION_PROBE_VERSION


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_takeout_location_wins_over_iso6709_tag(tmp_photo_dir, tmp_path):
    video = tmp_photo_dir / "IMG_8993.MP4"
    _write_quicktime_dated_video(video, iso6709="+36.1118-005.4991+144.647/")
    video.with_name(video.name + ".json").write_text(json.dumps({
        "title": video.name, "geoData": {"latitude": 48.8584, "longitude": 2.2945},
    }))

    entries = build_index(tmp_photo_dir, tmp_path / "cache.json", rebuild=True, thumb_cache_dir=tmp_path / "thumbs")
    entry = _by_name(entries, "IMG_8993.MP4")

    assert (entry.lat, entry.lon) == (48.8584, 2.2945)


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_location_backfilled_for_cached_entry_without_full_reprocess(tmp_photo_dir, tmp_path):
    """A video cached before location tags were read (or by an older,
    since-fixed parser) - its date already probed, an obsolete
    video_location_probed key and no video_location_probe_version - loads
    fine and gets just its tags re-probed, once, not a full reprocess."""
    _write_quicktime_dated_video(
        tmp_photo_dir / "IMG_8993.MP4", "2022-08-16T12:59:34+0200", "+36.1118-005.4991+144.647/"
    )
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True, thumb_cache_dir=tmp_path / "thumbs")

    old_cache = json.loads(cache_path.read_text())
    for entry in old_cache:
        if entry["is_video"]:
            entry["lat"] = entry["lon"] = None
            del entry["video_location_probe_version"]
            entry["video_location_probed"] = True  # the field this replaced
    cache_path.write_text(json.dumps(old_cache))

    with patch.object(indexer, "_file_content_hash", wraps=indexer._file_content_hash) as spy:
        entries = build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
        assert spy.call_count == 0
    entry = _by_name(entries, "IMG_8993.MP4")
    assert (entry.lat, entry.lon) == pytest.approx((36.1118, -5.4991))
    assert entry.date_is_guess is False

    with patch.object(indexer, "_quicktime_tags") as probe:
        build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
        probe.assert_not_called()


@pytest.mark.skipif(not HAVE_CV2 or shutil.which("ffmpeg") is None, reason="needs opencv and ffmpeg")
def test_video_with_no_location_tag_is_not_reprobed_every_launch(tmp_photo_dir, tmp_path):
    _write_video(tmp_photo_dir / "plain.mp4")
    cache_path = tmp_path / "cache.json"
    build_index(tmp_photo_dir, cache_path, rebuild=True, thumb_cache_dir=tmp_path / "thumbs")

    with patch.object(indexer, "_quicktime_tags") as probe:
        build_index(tmp_photo_dir, cache_path, rebuild=False, thumb_cache_dir=tmp_path / "thumbs")
        probe.assert_not_called()
