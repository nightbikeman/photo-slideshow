import io
import time
from unittest.mock import MagicMock, patch

from PIL import Image

from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.inference import InferenceService, _encode_for_upload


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


def test_is_busy_reflects_pending_lookups(tmp_path, qapp):
    entry = _entry(tmp_path)
    scene_resp = _fake_response({"scenes": []})
    analyze_resp = _fake_response({"objects": [], "faces": []})

    with patch("photo_slideshow.inference.requests.post", side_effect=[scene_resp, analyze_resp]):
        service = InferenceService("192.168.1.109", 8092, 8093)
        try:
            assert service.is_busy() is False

            service.lookup(entry)
            assert service.is_busy() is True
            assert _wait_for(lambda: not service.is_busy(), qapp)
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


# -- _encode_for_upload / resize_client delegation --------------------------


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


def test_encode_for_upload_uses_resize_client_when_given(tmp_path):
    entry = PhotoEntry(
        path=str(tmp_path / "photo.jpg"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        width=800, height=600,  # well under RESIZE_SERVICE_MAX_DIMENSION - no rescale expected
    )
    client = _FakeResizeClient(result=b"bytes-from-resize-service")

    data, scale = _encode_for_upload(entry, resize_client=client)

    assert data == b"bytes-from-resize-service"
    assert scale == 1.0
    assert client.calls == [(entry.path, "", 0, False)]


def test_encode_for_upload_computes_scale_for_a_downscaled_photo():
    # 3840 > image_render.MAX_DIMENSION (1920), so the resize service would
    # have downscaled by half - the box-rescale factor should be 2.0.
    entry = PhotoEntry(
        path="/photos/big.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=3840, height=2160,
    )
    client = _FakeResizeClient(result=b"downscaled-bytes")

    data, scale = _encode_for_upload(entry, resize_client=client)

    assert data == b"downscaled-bytes"
    assert scale == 2.0


def test_encode_for_upload_falls_back_locally_when_resize_client_fails(tmp_path):
    entry = _entry(tmp_path)
    client = _FakeResizeClient(exc=ConnectionError("fedora is down"))

    data, scale = _encode_for_upload(entry, resize_client=client)

    img = Image.open(io.BytesIO(data))
    assert img.format == "JPEG"
    assert scale == 1.0
    assert client.calls  # it was tried first


def test_encode_for_upload_uses_resize_client_for_videos_too(tmp_path):
    """A video's still-frame thumbnail is only resolvable by the resize
    service in remote-library mode (see resize_client.py's
    build_identity_relative_path_map) - _encode_for_upload itself doesn't
    know which mode it's in, so it always tries resize_client and leaves
    the "can this be resolved" decision to ResizeClient.render's own
    KeyError."""
    still = tmp_path / "still.jpg"
    Image.new("RGB", (320, 240)).save(still)
    entry = PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path=str(still), is_video=True,
    )
    client = _FakeResizeClient(result=b"bytes-from-resize-service")

    data, scale = _encode_for_upload(entry, resize_client=client)

    assert data == b"bytes-from-resize-service"
    assert client.calls == [(entry.path, "", 0, False)]


def test_encode_for_upload_falls_back_locally_for_videos_when_unresolvable(tmp_path):
    """Outside remote-library mode, ResizeClient.render can't resolve a
    video's (machine-local) thumbnail and raises - _encode_for_upload must
    fall back to reading it locally, same as any other resize_client
    failure."""
    still = tmp_path / "still.jpg"
    Image.new("RGB", (320, 240)).save(still)
    entry = PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path=str(still), is_video=True,
    )
    client = _FakeResizeClient(exc=KeyError(still))

    data, scale = _encode_for_upload(entry, resize_client=client)

    img = Image.open(io.BytesIO(data))
    assert img.format == "JPEG"


def test_inference_service_passes_resize_client_through_to_analyze(tmp_path, qapp):
    entry = _entry(tmp_path)
    client = _FakeResizeClient(result=b"resize-service-jpeg")
    scene_resp = _fake_response({"scenes": []})
    analyze_resp = _fake_response({"objects": [], "faces": []})

    with patch("photo_slideshow.inference.requests.post", side_effect=[scene_resp, analyze_resp]) as mock_post:
        service = InferenceService("192.168.1.109", 8092, 8093, resize_client=client)
        try:
            resolved = []
            service.resolved.connect(lambda path, result: resolved.append((path, result)))
            service.lookup(entry)
            assert _wait_for(lambda: resolved, qapp)
            assert client.calls, "InferenceService should have used the resize_client"
            uploaded_bytes = mock_post.call_args_list[0].kwargs["files"]["image"][1]
            assert uploaded_bytes == b"resize-service-jpeg"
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
