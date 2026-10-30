import json
import time
from unittest.mock import MagicMock, patch

import requests

from photo_slideshow.geocode import cache_key
from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.places import PlacesService, describe_place, format_place, place_labels

SCAFELL = (54.4541, -3.2116)
LONDON = (51.5, -0.12)

SCAFELL_INFO = {
    "hill": "Scafell Pike", "height_m": 978.07, "distance_m": 19,
    "areas": [{"name": "Lake District", "designation": "national_park"}],
}


def _fake_place_response(lat, lon):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    if abs(lat - SCAFELL[0]) < 0.01:
        resp.json.return_value = {
            "hill": {"near": True, "name": "Scafell Pike", "height_m": 978.07, "distance_m": 19, "radius_m": 500.0},
            "areas": [{"name": "Lake District", "designation": "national_park"}],
        }
    else:
        resp.json.return_value = {"hill": {"near": False, "radius_m": 500.0}, "areas": []}
    return resp


def _fake_get(url, params, timeout):
    return _fake_place_response(params["lat"], params["lon"])


def _entry(i, lat, lon):
    return PhotoEntry(path=f"/photos/{i}.jpg", mtime=0, size=0, taken_ts=1000.0 + i, lat=lat, lon=lon)


def _wait_until(predicate, qapp=None, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if qapp is not None:
            qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


# -- pure helpers ---------------------------------------------------------

def test_format_place_hill_then_areas():
    assert format_place(SCAFELL_INFO) == "Scafell Pike (978 m), Lake District"


def test_format_place_area_only_and_empty():
    assert format_place({"hill": None, "areas": [{"name": "Cairngorms", "designation": "national_park"}]}) == "Cairngorms"
    assert format_place({"hill": None, "height_m": None, "areas": []}) is None
    assert format_place(None) is None


def test_describe_place_spells_out_details():
    assert describe_place(SCAFELL_INFO) == "Scafell Pike (hill, 978 m, 19 m away); Lake District (national park)"
    assert describe_place({"hill": None, "areas": []}) is None


def test_place_labels():
    assert place_labels(SCAFELL_INFO) == [("Scafell Pike", "hill"), ("Lake District", "area")]
    assert place_labels(None) == []


# -- service ----------------------------------------------------------------

def test_lookup_miss_enqueues_resolves_and_persists(tmp_path, qapp):
    cache_path = tmp_path / "places-cache.json"
    with patch("photo_slideshow.places.requests.get", side_effect=_fake_get) as mock_get:
        places = PlacesService("host", 8100, cache_path)
        try:
            resolved = []
            places.resolved.connect(lambda key, info: resolved.append((key, info)))
            assert places.lookup(*SCAFELL) is None
            assert places.is_busy() is True
            assert _wait_until(lambda: resolved, qapp)
            key, info = resolved[0]
            assert key == cache_key(*SCAFELL)
            assert info["hill"] == "Scafell Pike"
            assert info["areas"] == [{"name": "Lake District", "designation": "national_park"}]
            assert places.lookup(*SCAFELL) == info  # now a synchronous hit
            assert mock_get.call_count == 1
            assert _wait_until(lambda: not places.is_busy())
        finally:
            places.stop()
    assert json.loads(cache_path.read_text())[cache_key(*SCAFELL)]["hill"] == "Scafell Pike"


def test_no_hill_nearby_is_cached_as_empty(tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_fake_get):
        places = PlacesService("host", 8100, tmp_path / "places-cache.json")
        try:
            places.lookup(*LONDON)
            assert _wait_until(lambda: places.cached(*LONDON) is not None)
            assert format_place(places.cached(*LONDON)) is None
        finally:
            places.stop()


def test_sweep_resolves_unique_uncached_locations_once(tmp_path):
    cache_path = tmp_path / "places-cache.json"
    cache_path.write_text(json.dumps({cache_key(*LONDON): {"hill": None, "height_m": None, "areas": []}}))
    entries = [_entry(0, *SCAFELL), _entry(1, *SCAFELL), _entry(2, *LONDON), _entry(3, None, None)]
    with patch("photo_slideshow.places.requests.get", side_effect=_fake_get) as mock_get:
        places = PlacesService("host", 8100, cache_path)
        try:
            finished = []
            places.sweep_finished.connect(lambda: finished.append(True))
            assert places.start_sweep(entries) is True
            assert _wait_until(lambda: not places.is_sweeping())
            assert mock_get.call_count == 1  # Scafell only: London was cached, the duplicate deduped, no-GPS skipped
            assert places.cached(*SCAFELL)["hill"] == "Scafell Pike"
            assert places.sweep_failed() is False
        finally:
            places.stop()
    assert cache_key(*SCAFELL) in json.loads(cache_path.read_text())


def test_sweep_is_abandoned_when_service_is_down_and_can_be_retried(tmp_path):
    entries = [_entry(i, 54.0 + i * 0.01, -3.0) for i in range(5)]
    with patch("photo_slideshow.places.requests.get", side_effect=requests.ConnectionError("down")) as mock_get:
        places = PlacesService("host", 8100, tmp_path / "places-cache.json")
        try:
            places.start_sweep(entries)
            assert _wait_until(lambda: not places.is_sweeping())
            assert places.sweep_failed() is True
            assert mock_get.call_count == 1  # gave up after the first failure instead of trying all 5
            assert places.is_busy() is False
            assert places.cached(*SCAFELL) is None  # failures are never cached
        finally:
            places.stop()

    with patch("photo_slideshow.places.requests.get", side_effect=_fake_get):
        places = PlacesService("host", 8100, tmp_path / "places-cache.json")
        try:
            places.start_sweep(entries)
            assert _wait_until(lambda: not places.is_sweeping())
            assert places.sweep_failed() is False
            assert all(places.cached(e.lat, e.lon) is not None for e in entries)
        finally:
            places.stop()


def test_start_sweep_is_a_no_op_while_one_is_running(tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_fake_get):
        places = PlacesService("host", 8100, tmp_path / "places-cache.json")
        try:
            places.stop()  # park the worker so the first sweep stays "running"
            assert places.start_sweep([_entry(0, *SCAFELL)]) is True
            assert places.start_sweep([_entry(0, *SCAFELL)]) is False
        finally:
            places.stop()
