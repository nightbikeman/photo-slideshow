import json
import time
from unittest.mock import MagicMock, patch

from photo_slideshow.geocode import Geocoder, cache_key


def test_cache_key_rounds_coordinates():
    assert cache_key(48.85837123, 2.29450001) == cache_key(48.8584, 2.2945)
    assert cache_key(48.85837123, 2.29450001) != cache_key(35.6812, 139.7671)


def _fake_response(city="Paris", country="France"):
    resp = MagicMock(ok=True)
    resp.json.return_value = {"address": {"city": city, "country": country}}
    return resp


def test_lookup_miss_enqueues_and_resolves(tmp_path, qapp):
    cache_path = tmp_path / "geocode-cache.json"

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()) as mock_get:
        geocoder = Geocoder(cache_path, "test-agent/1.0")
        try:
            resolved = []
            geocoder.resolved.connect(lambda key, name: resolved.append((key, name)))

            assert geocoder.lookup(48.8584, 2.2945) is None  # miss: enqueued, not resolved yet

            for _ in range(50):
                qapp.processEvents()
                if resolved:
                    break
                time.sleep(0.05)

            assert resolved == [(cache_key(48.8584, 2.2945), "Paris, France")]
            assert mock_get.called
        finally:
            geocoder.stop()


def test_cached_place_is_read_only_and_never_enqueues(tmp_path, qapp):
    cache_path = tmp_path / "geocode-cache.json"
    cache_path.write_text(json.dumps({cache_key(35.6812, 139.7671): "Tokyo, Japan"}))

    with patch("photo_slideshow.geocode.requests.get") as mock_get:
        geocoder = Geocoder(cache_path, "test-agent/1.0")
        try:
            assert geocoder.cached_place(35.6812, 139.7671) == "Tokyo, Japan"
            assert geocoder.cached_place(48.8584, 2.2945) is None  # miss: no enqueue, unlike lookup()
            qapp.processEvents()
            mock_get.assert_not_called()
        finally:
            geocoder.stop()


def test_lookup_hit_returns_synchronously_without_network(tmp_path, qapp):
    cache_path = tmp_path / "geocode-cache.json"
    cache_path.write_text(json.dumps({cache_key(35.6812, 139.7671): "Tokyo, Japan"}))

    with patch("photo_slideshow.geocode.requests.get") as mock_get:
        geocoder = Geocoder(cache_path, "test-agent/1.0")
        try:
            assert geocoder.lookup(35.6812, 139.7671) == "Tokyo, Japan"
            mock_get.assert_not_called()
        finally:
            geocoder.stop()


def test_is_busy_reflects_pending_lookups(tmp_path, qapp):
    cache_path = tmp_path / "geocode-cache.json"

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        geocoder = Geocoder(cache_path, "test-agent/1.0")
        try:
            assert geocoder.is_busy() is False

            geocoder.lookup(48.8584, 2.2945)
            assert geocoder.is_busy() is True

            for _ in range(50):
                qapp.processEvents()
                if not geocoder.is_busy():
                    break
                time.sleep(0.05)
            assert geocoder.is_busy() is False
        finally:
            geocoder.stop()


def test_resolved_lookup_persists_to_disk(tmp_path, qapp):
    cache_path = tmp_path / "geocode-cache.json"

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response("Kyoto", "Japan")):
        geocoder = Geocoder(cache_path, "test-agent/1.0")
        try:
            geocoder.lookup(35.0116, 135.7681)
            for _ in range(50):
                qapp.processEvents()
                if cache_path.is_file() and json.loads(cache_path.read_text()):
                    break
                time.sleep(0.05)
        finally:
            geocoder.stop()

    on_disk = json.loads(cache_path.read_text())
    assert on_disk[cache_key(35.0116, 135.7681)] == "Kyoto, Japan"
