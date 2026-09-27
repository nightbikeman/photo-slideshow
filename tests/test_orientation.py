import time
from unittest.mock import MagicMock, patch

from PIL import Image

from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.orientation import OrientationService


def _entry(tmp_path, name="photo.jpg") -> PhotoEntry:
    path = tmp_path / name
    Image.new("RGB", (320, 240), color=(10, 20, 30)).save(path)
    return PhotoEntry(path=str(path), mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None)


def _fake_response(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def _wait_for(predicate, qapp, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_request_resolves_with_rotation_and_confidence(tmp_path, qapp):
    entry = _entry(tmp_path)
    resp = _fake_response({"rotation_degrees": 90, "confidence": 0.87})

    with patch("photo_slideshow.orientation.requests.post", return_value=resp) as mock_post:
        service = OrientationService("192.168.1.109", 8096)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            service.request(entry)
            assert _wait_for(lambda: resolved, qapp)

            path, result = resolved[0]
            assert path == entry.path
            assert result.rotation_degrees == 90
            assert result.confidence == 0.87
            assert result.error is None
            assert mock_post.call_args.args[0] == "http://192.168.1.109:8096/classify-orientation"
        finally:
            service.stop()


def test_lookup_miss_enqueues_then_hit_returns_cached(tmp_path, qapp):
    entry = _entry(tmp_path)
    resp = _fake_response({"rotation_degrees": 180, "confidence": 0.7})

    with patch("photo_slideshow.orientation.requests.post", return_value=resp) as mock_post:
        service = OrientationService("192.168.1.109", 8096)
        try:
            assert service.lookup(entry) is None  # miss: enqueued, not resolved yet
            assert _wait_for(lambda: service.lookup(entry) is not None, qapp)

            mock_post.reset_mock()
            result = service.lookup(entry)
            assert result is not None
            assert result.rotation_degrees == 180
            assert result.confidence == 0.7
            mock_post.assert_not_called()  # served from cache, no new request
        finally:
            service.stop()


def test_request_and_lookup_share_the_same_dedup_and_cache(tmp_path, qapp):
    """request() (used by app.py's real auto-apply path) and lookup()
    (used by the 'i' overlay's diagnostic display) must not double-fetch
    the same photo just because a different caller asked."""
    entry = _entry(tmp_path)
    resp = _fake_response({"rotation_degrees": 90, "confidence": 0.5})

    with patch("photo_slideshow.orientation.requests.post", return_value=resp) as mock_post:
        service = OrientationService("192.168.1.109", 8096)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            service.request(entry)
            assert _wait_for(lambda: resolved, qapp)
            assert mock_post.call_count == 1

            # a lookup() for the same, now-cached, photo must not re-fetch
            result = service.lookup(entry)
            assert result is not None
            assert result.rotation_degrees == 90
            assert mock_post.call_count == 1
        finally:
            service.stop()


def test_rotation_degrees_is_normalized_to_0_359(tmp_path, qapp):
    entry = _entry(tmp_path)
    resp = _fake_response({"rotation_degrees": 450.0, "confidence": 0.5})  # 450 % 360 == 90

    with patch("photo_slideshow.orientation.requests.post", return_value=resp):
        service = OrientationService("192.168.1.109", 8096)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))
            service.request(entry)
            assert _wait_for(lambda: resolved, qapp)
            assert resolved[0][1].rotation_degrees == 90
        finally:
            service.stop()


def test_is_busy_reflects_pending_requests(tmp_path, qapp):
    entry = _entry(tmp_path)
    resp = _fake_response({"rotation_degrees": 0, "confidence": 0.5})

    with patch("photo_slideshow.orientation.requests.post", return_value=resp):
        service = OrientationService("192.168.1.109", 8096)
        try:
            assert service.is_busy() is False

            service.request(entry)
            assert service.is_busy() is True
            assert _wait_for(lambda: not service.is_busy(), qapp)
        finally:
            service.stop()


def test_unreachable_service_reports_error_without_crashing(tmp_path, qapp):
    import requests as requests_module

    entry = _entry(tmp_path)

    with patch("photo_slideshow.orientation.requests.post", side_effect=requests_module.ConnectionError("refused")):
        service = OrientationService("192.168.1.109", 8096)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            service.request(entry)
            assert _wait_for(lambda: resolved, qapp)

            _, result = resolved[0]
            assert result.rotation_degrees == 0
            assert result.error is not None
        finally:
            service.stop()


class _FakeResizeClient:
    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc
        self.calls = []

    def render(self, entry, caption, rotation, correct_exif=True):
        self.calls.append((entry.path, caption, rotation, correct_exif))
        if self.exc is not None:
            raise self.exc
        return self.result


def test_service_passes_resize_client_through(tmp_path, qapp):
    entry = _entry(tmp_path)
    client = _FakeResizeClient(result=b"resize-service-jpeg")
    resp = _fake_response({"rotation_degrees": 0, "confidence": 0.9})

    with patch("photo_slideshow.orientation.requests.post", return_value=resp) as mock_post:
        service = OrientationService("192.168.1.109", 8096, resize_client=client)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))
            service.request(entry)
            assert _wait_for(lambda: resolved, qapp)
            assert client.calls, "OrientationService should have used the resize_client"
            uploaded_bytes = mock_post.call_args.kwargs["files"]["image"][1]
            assert uploaded_bytes == b"resize-service-jpeg"
        finally:
            service.stop()
