import json
import time
from pathlib import Path
from unittest.mock import patch

import piexif
import pytest
from PIL import Image

from photo_slideshow import indexer
from photo_slideshow.indexer import PhotoEntry, build_index, filter_by_min_size, thin_bursts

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
