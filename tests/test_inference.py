import time
from unittest.mock import MagicMock, patch

from PIL import Image

from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.inference import InferenceService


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


def test_lookup_miss_enqueues_and_resolves(tmp_path, qapp):
    entry = _entry(tmp_path)
    scene_resp = _fake_response({"scenes": [{"label": "beach", "confidence": 0.82}]})
    analyze_resp = _fake_response({
        "objects": [{"label": "dog", "confidence": 0.9, "box": [0, 0, 1, 1]}],
        "faces": [{"name": "Steve", "confidence": 0.95, "box": [0, 0, 1, 1]}],
    })

    with patch("photo_slideshow.inference.requests.post", side_effect=[scene_resp, analyze_resp]) as mock_post:
        service = InferenceService("192.168.1.109", 8092, 8093)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            assert service.lookup(entry) is None  # miss: enqueued, not resolved yet
            assert _wait_for(lambda: resolved, qapp)

            path, result = resolved[0]
            assert path == entry.path
            assert result.scenes == [{"label": "beach", "confidence": 0.82}]
            assert result.objects[0]["label"] == "dog"
            assert result.faces[0]["name"] == "Steve"
            assert result.error is None
            assert mock_post.call_count == 2
        finally:
            service.stop()


def test_lookup_hit_returns_synchronously_without_network(tmp_path, qapp):
    entry = _entry(tmp_path)
    scene_resp = _fake_response({"scenes": []})
    analyze_resp = _fake_response({"objects": [], "faces": []})

    with patch("photo_slideshow.inference.requests.post", side_effect=[scene_resp, analyze_resp]) as mock_post:
        service = InferenceService("192.168.1.109", 8092, 8093)
        try:
            assert service.lookup(entry) is None
            assert _wait_for(lambda: service.lookup(entry) is not None, qapp)

            mock_post.reset_mock()
            result = service.lookup(entry)
            assert result is not None
            mock_post.assert_not_called()
        finally:
            service.stop()


def test_face_and_object_boxes_rescaled_when_image_is_downscaled(tmp_path, qapp):
    """A photo larger than MAX_DIMENSION gets downscaled before upload
    (inference.py:_encode_for_upload), so any box the service returns is in
    the *downscaled* image's pixel space - it must be rescaled back to the
    original file's dimensions before app.py's face overlay can use it."""
    path = tmp_path / "big.jpg"
    Image.new("RGB", (3200, 1600), color=(1, 2, 3)).save(path)  # 2x MAX_DIMENSION
    entry = PhotoEntry(path=str(path), mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None)

    scene_resp = _fake_response({"scenes": []})
    analyze_resp = _fake_response({
        "objects": [{"label": "dog", "confidence": 0.9, "box": [10, 20, 30, 40]}],
        "faces": [{"name": "Steve", "confidence": 0.95, "box": [50, 60, 70, 80]}],
    })

    with patch("photo_slideshow.inference.requests.post", side_effect=[scene_resp, analyze_resp]):
        service = InferenceService("192.168.1.109", 8092, 8093)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            service.lookup(entry)
            assert _wait_for(lambda: resolved, qapp)

            _, result = resolved[0]
            # uploaded image was downscaled by 0.5 (1600/3200), so boxes
            # scale back up by 2x to land in the original 3200x1600 space
            assert result.objects[0]["box"] == [20, 40, 60, 80]
            assert result.faces[0]["box"] == [100, 120, 140, 160]
        finally:
            service.stop()


def test_unreachable_service_reports_error_without_crashing(tmp_path, qapp):
    import requests as requests_module

    entry = _entry(tmp_path)

    with patch("photo_slideshow.inference.requests.post", side_effect=requests_module.ConnectionError("refused")):
        service = InferenceService("192.168.1.109", 8092, 8093)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))

            service.lookup(entry)
            assert _wait_for(lambda: resolved, qapp)

            _, result = resolved[0]
            assert result.scenes == []
            assert result.objects == []
            assert result.faces == []
            assert result.error is not None
        finally:
            service.stop()
