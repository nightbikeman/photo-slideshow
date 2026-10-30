import http.cookiejar
import io
import json
import threading
import time
import urllib.error
import urllib.request
from unittest.mock import MagicMock

import pytest
from PIL import Image

import photo_slideshow.web_viewer as web_viewer
from photo_slideshow.classify import Suggestion
from photo_slideshow.geocode import cache_key
from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.inference import InferenceResult
from photo_slideshow.web_viewer import SESSION_COOKIE_NAME, WebViewerServer


def _make_entries(tmp_path, n=5):
    entries = []
    for i in range(n):
        photo = tmp_path / f"photo{i}.jpg"
        Image.new("RGB", (80, 60), color=(i * 10, 0, 0)).save(photo)
        entries.append(PhotoEntry(path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=80, height=60))
    return entries


def _make_video_entry(tmp_path):
    photo = tmp_path / "clip.jpg"  # still-frame thumbnail; the video file itself is irrelevant to these tests
    Image.new("RGB", (80, 60)).save(photo)
    return PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        width=80, height=60, display_path=str(photo), is_video=True,
    )


class _FakeInference:
    """Stand-in for InferenceService: no threads, no network - `lookup`
    returns whatever was configured, synchronously."""

    def __init__(self, result: InferenceResult | None = None, per_path: dict | None = None):
        self._result = result
        self._per_path = per_path or {}

    def lookup(self, entry):
        return self._per_path.get(entry.path, self._result)


class _FakeClassify:
    """Stand-in for ClassifyService. `resolves_after` simulates the real
    service's async pending/resolved cycle: lookup_filter(label) returns
    None (still loading) for that many calls, then the configured result -
    lets tests exercise the /api/filter -> /api/filter/status polling path
    without real threads or timing."""

    def __init__(self, categories: list[Suggestion] | None = None, resolves_after: int = 0):
        self._categories = categories
        self._resolves_after = resolves_after
        self._filter_calls: dict[str, int] = {}
        self._filter_results: dict[str, frozenset] = {}

    def set_filter_result(self, label: str, relative_paths):
        self._filter_results[label] = frozenset(relative_paths)

    def ensure_categories_loading(self):
        pass

    def cached_categories(self):
        return self._categories

    def lookup_filter(self, label: str):
        self._filter_calls[label] = self._filter_calls.get(label, 0) + 1
        if self._filter_calls[label] <= self._resolves_after:
            return None
        return self._filter_results.get(label, frozenset())


@pytest.fixture
def server(tmp_path):
    entries = _make_entries(tmp_path)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=5000, fade_ms=300)
    srv.start()
    yield srv
    srv.stop()


def _opener_with_cookies():
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar)), jar


def test_index_page_sets_session_cookie(server):
    opener, jar = _opener_with_cookies()
    resp = opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("text/html")
    assert any(c.name == SESSION_COOKIE_NAME for c in jar)


def test_index_page_includes_mobile_touch_controls(server):
    """Cheap regression guard for the mobile control bar/gestures (no
    headless browser in this suite to exercise them for real) - just
    confirms the markup/CSS they depend on hasn't been accidentally lost."""
    opener, _jar = _opener_with_cookies()
    html = opener.open(f"http://127.0.0.1:{server.port}/", timeout=5).read().decode("utf-8")
    assert 'id="controlBar"' in html
    assert "touch-action: manipulation" in html
    assert "env(safe-area-inset-bottom)" in html
    assert 'class="panelClose"' in html


def test_next_advances_through_all_entries_without_immediate_repeat(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)

    seen_ids = []
    for _ in range(30):
        resp = opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)
        state = json.loads(resp.read())
        seen_ids.append(state["id"])

    assert set(seen_ids) == {0, 1, 2, 3, 4}
    assert all(a != b for a, b in zip(seen_ids, seen_ids[1:]))


def test_two_sessions_are_independent(server):
    opener_a, jar_a = _opener_with_cookies()
    opener_b, jar_b = _opener_with_cookies()

    opener_a.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener_b.open(f"http://127.0.0.1:{server.port}/", timeout=5)

    cookie_a = next(c.value for c in jar_a if c.name == SESSION_COOKIE_NAME)
    cookie_b = next(c.value for c in jar_b if c.name == SESSION_COOKIE_NAME)
    assert cookie_a != cookie_b

    with server._httpd.lock:
        assert len(server._httpd.sessions) == 2


def test_photo_endpoint_returns_valid_jpeg_for_each_entry(server):
    for i in range(5):
        resp = urllib.request.urlopen(f"http://127.0.0.1:{server.port}/photo/{i}", timeout=5)
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "image/jpeg"


def test_photo_endpoint_returns_placeholder_when_render_totally_fails(tmp_path):
    """Remote-library mode: entry.path is an opaque relative id with no
    local file behind it, so if the resize service also fails there's
    nothing left to fall back to - the endpoint should still return 200
    with a placeholder image rather than erroring."""
    entry = PhotoEntry(path="Pictures/nope.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    srv = WebViewerServer(entries=[entry], geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        resp = urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/photo/0", timeout=5)
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "image/jpeg"
        img = Image.open(io.BytesIO(resp.read()))
        assert img.format == "JPEG"
    finally:
        srv.stop()


def test_photo_endpoint_404s_for_out_of_range_id(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/photo/999", timeout=5)
    assert exc_info.value.code == 404


def test_photo_endpoint_404s_for_non_integer_id(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/photo/abc", timeout=5)
    assert exc_info.value.code == 404


def test_unknown_path_404s(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/nope", timeout=5)
    assert exc_info.value.code == 404


def test_stop_is_safe_without_start(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.stop()  # must not raise or hang


def test_prev_steps_back_through_history_without_reshuffling(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)

    forward_ids = []
    for _ in range(4):
        resp = opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)
        forward_ids.append(json.loads(resp.read())["id"])

    resp = opener.open(f"http://127.0.0.1:{server.port}/api/prev", timeout=5)
    assert json.loads(resp.read())["id"] == forward_ids[-2]
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/prev", timeout=5)
    assert json.loads(resp.read())["id"] == forward_ids[-3]


def test_prev_at_start_of_history_is_a_no_op(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)
    first_id = json.loads(resp.read())["id"]

    resp = opener.open(f"http://127.0.0.1:{server.port}/api/prev", timeout=5)
    assert json.loads(resp.read())["id"] == first_id


def test_rotate_accumulates_by_90_degrees_and_is_reflected_in_next_state(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)

    resp = opener.open(f"http://127.0.0.1:{server.port}/api/rotate", timeout=5)
    assert json.loads(resp.read())["rotation"] == 90
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/rotate", timeout=5)
    assert json.loads(resp.read())["rotation"] == 180


def test_rotate_before_any_photo_shown_is_409(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        opener.open(f"http://127.0.0.1:{server.port}/api/rotate", timeout=5)
    assert exc_info.value.code == 409


def test_rotation_is_shared_across_sessions(tmp_path):
    """A photo's rotation is its own property, not a per-viewer setting -
    one session rotating it must be visible to a different session that
    never touched it itself."""
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=5000, fade_ms=300)
    srv.start()
    try:
        opener_a, _ = _opener_with_cookies()
        opener_b, _ = _opener_with_cookies()
        opener_a.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener_a.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        opener_b.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener_b.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)

        resp = opener_a.open(f"http://127.0.0.1:{srv.port}/api/rotate", timeout=5)
        assert json.loads(resp.read())["rotation"] == 90

        # session B is still at hist_pos 0, so /api/prev is a no-op
        # navigation - just re-reads the (shared) current state.
        resp = opener_b.open(f"http://127.0.0.1:{srv.port}/api/prev", timeout=5)
        assert json.loads(resp.read())["rotation"] == 90
    finally:
        srv.stop()


def test_server_seeds_rotation_from_constructor(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=5000, fade_ms=300,
        rotation_by_path={entries[0].path: 180},
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        assert json.loads(resp.read())["rotation"] == 180
    finally:
        srv.stop()


def test_rotate_patches_prefs_client_when_configured(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    mock_client = MagicMock()
    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=5000, fade_ms=300, prefs_client=mock_client,
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/rotate", timeout=5)
        mock_client.patch.assert_called_once_with(entries[0].path, rotation_degrees=90)
    finally:
        srv.stop()


def test_server_stop_stops_prefs_client(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    mock_client = MagicMock()
    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=5000, fade_ms=300, prefs_client=mock_client,
    )
    srv.start()
    srv.stop()
    mock_client.stop.assert_called_once()


def test_info_before_any_photo_shown_is_409(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        opener.open(f"http://127.0.0.1:{server.port}/api/info", timeout=5)
    assert exc_info.value.code == 409


def test_info_includes_file_path_and_dimensions(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)

    resp = opener.open(f"http://127.0.0.1:{server.port}/api/info", timeout=5)
    lines = json.loads(resp.read())["lines"]
    assert any(line.startswith("File: ") for line in lines)
    assert any("80 x 60" in line for line in lines)


def test_info_delegates_exif_to_resize_client_when_configured(server):
    class _FakeResizeClient:
        def get_exif(self, entry):
            return [("Make", "FakeCam")]

    server._httpd.resize_client = _FakeResizeClient()

    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/info", timeout=5)
    lines = json.loads(resp.read())["lines"]
    assert "  Make: FakeCam" in lines


def test_info_falls_back_to_local_read_when_resize_client_fails(server):
    class _FailingResizeClient:
        def get_exif(self, entry):
            raise ConnectionError("fedora is down")

    server._httpd.resize_client = _FailingResizeClient()

    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/info", timeout=5)
    lines = json.loads(resp.read())["lines"]
    assert any(line.startswith("File: ") for line in lines)  # still works, via local fallback


def test_caption_uses_geocode_cache(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (80, 60)).save(photo)
    entry = PhotoEntry(
        path=str(photo), mtime=0, size=0, taken_ts=1700000000, lat=48.85, lon=2.35, width=80, height=60,
    )
    geocode_cache = {cache_key(48.85, 2.35): "Paris, France"}

    srv = WebViewerServer(entries=[entry], geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        state = json.loads(resp.read())
        assert "Paris, France" in state["caption"]
    finally:
        srv.stop()


def test_caption_and_info_prefer_entered_location_and_show_description(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (80, 60)).save(photo)
    entry = PhotoEntry(
        path=str(photo), mtime=0, size=0, taken_ts=1700000000, lat=48.85, lon=2.35, width=80, height=60,
    )
    geocode_cache = {cache_key(48.85, 2.35): "Paris, France"}

    srv = WebViewerServer(
        entries=[entry], geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0,
        location_by_path={entry.path: "Eiffel Tower"}, description_by_path={entry.path: "Honeymoon"},
        date_by_path={entry.path: "1982-11"},
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        state = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5).read())
        assert state["caption"].startswith("Eiffel Tower  ·  November 1982")
        assert state["caption"].endswith("\nHoneymoon")
        assert "Paris" not in state["caption"]
        lines = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/info", timeout=5).read())["lines"]
        assert "Location: Eiffel Tower (entered manually)" in lines
        assert "Description: Honeymoon" in lines
        assert any(line.startswith("Taken: 2023-11-14") for line in lines)
        assert "Date entered: November 1982 (1982-11)" in lines
    finally:
        srv.stop()


# -- face highlighting ('v') ---------------------------------------------


def test_faces_unavailable_without_inference_configured(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    opener.open(f"http://127.0.0.1:{server.port}/api/next", timeout=5)

    resp = opener.open(f"http://127.0.0.1:{server.port}/api/faces", timeout=5)
    data = json.loads(resp.read())
    assert data["status"] == "unavailable"
    assert "--inference-host" in data["message"]


def test_faces_before_any_photo_shown_is_409(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        opener.open(f"http://127.0.0.1:{server.port}/api/faces", timeout=5)
    assert exc_info.value.code == 409


def test_faces_reports_loading_while_inference_has_no_cached_result(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, inference=_FakeInference(result=None)
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/faces", timeout=5)
        assert json.loads(resp.read())["status"] == "loading"
    finally:
        srv.stop()


def test_faces_returns_boxes_once_inference_resolves(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    faces = [{"box": [10, 10, 30, 30], "name": "Steve", "confidence": 0.95}]
    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0,
        inference=_FakeInference(result=InferenceResult(faces=faces)),
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/faces", timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert data["faces"] == faces
        assert data["width"] == 80 and data["height"] == 60
    finally:
        srv.stop()


def test_faces_rotation_combines_exif_orientation_and_manual_rotate(tmp_path):
    """Regression test: the served photo (render_photo) always bakes EXIF
    orientation correction into the displayed image on top of any manual
    'r'-key rotation - face boxes (given in raw, un-rotated pixel space)
    need that same combined rotation to land in the right place, not just
    the manual part, or they end up positioned for the wrong orientation
    entirely (looking like no faces were found)."""
    photo = tmp_path / "sideways.jpg"
    Image.new("RGB", (80, 60)).save(photo)
    entry = PhotoEntry(
        path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        width=80, height=60, exif_orientation=6,  # -> 90 degrees clockwise
    )
    srv = WebViewerServer(
        entries=[entry], geocode_cache={}, port=0, interval_ms=1000, fade_ms=0,
        inference=_FakeInference(result=InferenceResult(faces=[{"box": [0, 0, 1, 1]}])),
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/rotate", timeout=5)  # manual +90 on top of it
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/faces", timeout=5)
        data = json.loads(resp.read())
        assert data["rotation"] == 180  # 90 (exif) + 90 (manual)
    finally:
        srv.stop()


def test_faces_unavailable_for_video_entries(tmp_path):
    entry = _make_video_entry(tmp_path)
    srv = WebViewerServer(
        entries=[entry], geocode_cache={}, port=0, interval_ms=1000, fade_ms=0,
        inference=_FakeInference(result=InferenceResult(faces=[{"box": [0, 0, 1, 1]}])),
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/faces", timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "unavailable"
        assert "video" in data["message"].lower()
    finally:
        srv.stop()


# -- category/place filter ('f') ------------------------------------------


def test_filter_categories_unavailable_without_classify_or_locations(server):
    opener, _ = _opener_with_cookies()
    opener.open(f"http://127.0.0.1:{server.port}/", timeout=5)
    resp = opener.open(f"http://127.0.0.1:{server.port}/api/filter/categories", timeout=5)
    data = json.loads(resp.read())
    assert data["status"] == "unavailable"


def test_filter_categories_includes_locations_even_without_classify(tmp_path):
    entries = [
        PhotoEntry(path=str(tmp_path / "a.jpg"), mtime=0, size=0, taken_ts=None, lat=48.85, lon=2.35, width=80, height=60),
        PhotoEntry(path=str(tmp_path / "b.jpg"), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=80, height=60),
    ]
    for e in entries:
        Image.new("RGB", (80, 60)).save(e.path)
    geocode_cache = {cache_key(48.85, 2.35): "Paris, France"}

    srv = WebViewerServer(entries=entries, geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories", timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert data["suggestions"] == [{"label": "Paris, France", "kind": "location", "count": 1, "display": "Paris, France"}]
    finally:
        srv.stop()


def test_filter_categories_reports_loading_until_classify_resolves(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    classify = _FakeClassify(categories=None)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, classify=classify)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories", timeout=5)
        assert json.loads(resp.read())["status"] == "loading"

        classify._categories = [Suggestion(label="beach", kind="scene", count=3), Suggestion(label="Steve", kind="face", count=7)]
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories", timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert {"label": "beach", "kind": "scene", "count": 3, "display": "beach"} in data["suggestions"]
        assert {"label": "Steve", "kind": "face", "count": 7, "display": "Steve (face)"} in data["suggestions"]
    finally:
        srv.stop()


def test_apply_location_filter_restricts_playlist_to_matches(tmp_path):
    paris = PhotoEntry(path=str(tmp_path / "paris.jpg"), mtime=0, size=0, taken_ts=None, lat=48.85, lon=2.35, width=80, height=60)
    tokyo = PhotoEntry(path=str(tmp_path / "tokyo.jpg"), mtime=0, size=0, taken_ts=None, lat=35.68, lon=139.69, width=80, height=60)
    for e in (paris, tokyo):
        Image.new("RGB", (80, 60)).save(e.path)
    geocode_cache = {cache_key(48.85, 2.35): "Paris, France", cache_key(35.68, 139.69): "Tokyo, Japan"}

    srv = WebViewerServer(entries=[paris, tokyo], geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)

        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": [{"label": "Paris, France", "kind": "location", "display": "Paris, France"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = opener.open(req, timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert data["active_filter"] == {"names": "Paris, France", "count": 1}
        assert data["entry"]["id"] == srv._httpd.entry_id_by_path[paris.path]
        assert data["entry"]["active_filter"] == {"names": "Paris, France", "count": 1}

        for _ in range(10):
            resp = opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
            state = json.loads(resp.read())
            assert state["id"] == srv._httpd.entry_id_by_path[paris.path]
            assert state["active_filter"] == {"names": "Paris, France", "count": 1}
    finally:
        srv.stop()


def test_apply_filter_with_no_matches_leaves_filter_uncleared(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)

        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": [{"label": "Nowhere", "kind": "location", "display": "Nowhere"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = opener.open(req, timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "error"
        assert "Nowhere" in data["message"]
    finally:
        srv.stop()


def test_apply_category_filter_polls_until_classify_resolves(tmp_path):
    entries = _make_entries(tmp_path, n=3)  # photo0.jpg, photo1.jpg, photo2.jpg, relative to tmp_path
    classify = _FakeClassify(resolves_after=1)
    classify.set_filter_result("beach", {"photo1.jpg"})

    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, photo_root=tmp_path, classify=classify
    )
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)

        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": [{"label": "beach", "kind": "scene", "display": "beach"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = opener.open(req, timeout=5)
        assert json.loads(resp.read())["status"] == "loading"

        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/filter/status", timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert data["entry"]["id"] == srv._httpd.entry_id_by_path[str(tmp_path / "photo1.jpg")]
    finally:
        srv.stop()


def test_clear_filter_restores_full_library(tmp_path):
    paris = PhotoEntry(path=str(tmp_path / "paris.jpg"), mtime=0, size=0, taken_ts=None, lat=48.85, lon=2.35, width=80, height=60)
    tokyo = PhotoEntry(path=str(tmp_path / "tokyo.jpg"), mtime=0, size=0, taken_ts=None, lat=35.68, lon=139.69, width=80, height=60)
    for e in (paris, tokyo):
        Image.new("RGB", (80, 60)).save(e.path)
    geocode_cache = {cache_key(48.85, 2.35): "Paris, France", cache_key(35.68, 139.69): "Tokyo, Japan"}

    srv = WebViewerServer(entries=[paris, tokyo], geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)

        apply_req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": [{"label": "Paris, France", "kind": "location", "display": "Paris, France"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener.open(apply_req, timeout=5)

        clear_req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = opener.open(clear_req, timeout=5)
        data = json.loads(resp.read())
        assert data["status"] == "ok"
        assert data["active_filter"] is None
        assert data["entry"]["active_filter"] is None

        seen_ids = set()
        for _ in range(20):
            resp = opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
            seen_ids.add(json.loads(resp.read())["id"])
        assert seen_ids == {srv._httpd.entry_id_by_path[paris.path], srv._httpd.entry_id_by_path[tokyo.path]}
    finally:
        srv.stop()


# -- render cache & background preload ------------------------------------


def _count_renders(monkeypatch):
    """Wraps render_captioned_image to record every (path, rotation) it's
    actually asked to render, so tests can check the cache/preload avoid
    redundant work instead of just checking response correctness."""
    calls = []
    original = web_viewer.render_captioned_image

    def counting(entry, caption, rotation=0, resize_client=None):
        calls.append((entry.path, rotation))
        return original(entry, caption, rotation, resize_client=resize_client)

    monkeypatch.setattr(web_viewer, "render_captioned_image", counting)
    return calls


def test_repeated_photo_requests_are_served_from_cache(tmp_path, monkeypatch):
    calls = _count_renders(monkeypatch)
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/photo/0", timeout=5).read()
        urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/photo/0", timeout=5).read()
        assert calls == [(entries[0].path, 0)]  # second request hit the cache, not a fresh render
    finally:
        srv.stop()


def test_navigation_preloads_the_upcoming_photo_in_the_background(tmp_path, monkeypatch):
    calls = _count_renders(monkeypatch)
    entries = _make_entries(tmp_path, n=5)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        resp = opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5)
        current_id = json.loads(resp.read())["id"]

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not calls:
            time.sleep(0.05)

        # The background preload rendered the *upcoming* photo, not the one
        # /api/next just reported (and no /photo/ request was ever made) -
        # by the time the client asks for it, it should already be cached.
        assert len(calls) == 1
        assert calls[0] != (entries[current_id].path, 0)
    finally:
        srv.stop()


def test_photo_is_delegated_to_a_configured_resize_service(tmp_path):
    """End-to-end: with resize_host set, /photo/ should be served by an
    actual remote resize service's render, not this process's own local
    one - proven by the two rendering different image sizes for what the
    client thinks is 'the same' photo (its own local file is a stand-in;
    the resize service's copy under its own root is authoritative)."""
    from photo_slideshow.resize_service import ResizeServer

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    Image.new("RGB", (80, 60)).save(local_dir / "photo0.jpg")
    entries = [PhotoEntry(path=str(local_dir / "photo0.jpg"), mtime=0, size=0, taken_ts=None, lat=None, lon=None)]

    resize_root = tmp_path / "resize_root"
    resize_root.mkdir()
    Image.new("RGB", (500, 400)).save(resize_root / "photo0.jpg")
    resize_srv = ResizeServer(("127.0.0.1", 0), {None: resize_root})
    resize_thread = threading.Thread(target=resize_srv.serve_forever, daemon=True)
    resize_thread.start()

    srv = WebViewerServer(
        entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0,
        photo_root=local_dir, resize_host="127.0.0.1", resize_port=resize_srv.server_address[1],
    )
    srv.start()
    try:
        img = Image.open(io.BytesIO(urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/photo/0", timeout=5).read()))
        assert img.size == (500, 400)  # the resize service's version, not the local 80x60 file
    finally:
        srv.stop()
        resize_srv.shutdown()
        resize_srv.server_close()


# -- places service (hills / protected areas, 'L') ---------------------------

class _FakePlaces:
    """Stands in for PlacesService: a fixed cache, no network, no thread."""

    def __init__(self, cache=None, sweeping=False, failed=False):
        self._cache = dict(cache or {})
        self._sweeping = sweeping
        self._failed = failed
        self.sweeps_started = 0

    def cached(self, lat, lon):
        return self._cache.get(cache_key(lat, lon))

    def lookup(self, lat, lon):
        return self.cached(lat, lon)

    def is_sweeping(self):
        return self._sweeping

    def sweep_failed(self):
        return self._failed

    def start_sweep(self, entries):
        self.sweeps_started += 1
        return True


_SCAFELL_INFO = {
    "hill": "Scafell Pike", "height_m": 978.07, "distance_m": 19,
    "areas": [{"name": "Lake District", "designation": "national_park"}],
}
_KESWICK_INFO = {"hill": None, "height_m": None, "distance_m": None,
                 "areas": [{"name": "Lake District", "designation": "national_park"}]}


def _place_entries(tmp_path):
    scafell = PhotoEntry(path=str(tmp_path / "scafell.jpg"), mtime=0, size=0, taken_ts=1700000000, lat=54.4541, lon=-3.2116, width=80, height=60)
    keswick = PhotoEntry(path=str(tmp_path / "keswick.jpg"), mtime=0, size=0, taken_ts=1700000000, lat=54.6, lon=-3.13, width=80, height=60)
    london = PhotoEntry(path=str(tmp_path / "london.jpg"), mtime=0, size=0, taken_ts=1700000000, lat=51.5, lon=-0.12, width=80, height=60)
    for e in (scafell, keswick, london):
        Image.new("RGB", (80, 60)).save(e.path)
    places = _FakePlaces({
        cache_key(scafell.lat, scafell.lon): _SCAFELL_INFO,
        cache_key(keswick.lat, keswick.lon): _KESWICK_INFO,
        cache_key(london.lat, london.lon): {"hill": None, "height_m": None, "distance_m": None, "areas": []},
    })
    return scafell, keswick, london, places


def test_caption_and_info_prepend_places_result_to_geocoded_name(tmp_path):
    scafell, _, _, places = _place_entries(tmp_path)
    geocode_cache = {cache_key(scafell.lat, scafell.lon): "Seathwaite, United Kingdom"}
    srv = WebViewerServer(entries=[scafell], geocode_cache=geocode_cache, port=0, interval_ms=1000, fade_ms=0, places=places)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        state = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5).read())
        assert state["caption"].startswith("Scafell Pike (978 m), Lake District · Seathwaite, United Kingdom")
        info = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/info", timeout=5).read())
        assert "Place: Scafell Pike (hill, 978 m, 19 m away); Lake District (national park)" in "\n".join(info["lines"])
    finally:
        srv.stop()


def test_place_categories_list_areas_then_hills(tmp_path):
    scafell, keswick, london, places = _place_entries(tmp_path)
    srv = WebViewerServer(entries=[scafell, keswick, london], geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, places=places)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        data = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories?scope=places", timeout=5).read())
        assert data["status"] == "ok"
        assert data["suggestions"] == [
            {"label": "Lake District", "kind": "area", "count": 2, "display": "Lake District (area)"},
            {"label": "Scafell Pike", "kind": "hill", "count": 1, "display": "Scafell Pike (hill)"},
        ]
    finally:
        srv.stop()


def test_place_categories_unavailable_without_places_and_loading_while_sweeping(tmp_path):
    entries = _make_entries(tmp_path, n=1)
    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        data = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories?scope=places", timeout=5).read())
        assert data["status"] == "unavailable"
    finally:
        srv.stop()

    srv = WebViewerServer(entries=entries, geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, places=_FakePlaces(sweeping=True))
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        data = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories?scope=places", timeout=5).read())
        assert data["status"] == "loading"
    finally:
        srv.stop()


def test_place_categories_retry_a_failed_sweep(tmp_path):
    places = _FakePlaces(failed=True)
    srv = WebViewerServer(entries=_make_entries(tmp_path, n=1), geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, places=places)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        data = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/filter/categories?scope=places", timeout=5).read())
        assert places.sweeps_started == 1
        assert "Couldn't reach" in data["message"]
    finally:
        srv.stop()


def test_apply_hill_filter_restricts_playlist_without_classify(tmp_path):
    scafell, keswick, london, places = _place_entries(tmp_path)
    srv = WebViewerServer(entries=[scafell, keswick, london], geocode_cache={}, port=0, interval_ms=1000, fade_ms=0, places=places)
    srv.start()
    try:
        opener, _ = _opener_with_cookies()
        opener.open(f"http://127.0.0.1:{srv.port}/", timeout=5)
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/api/filter",
            data=json.dumps({"selections": [{"label": "Lake District", "kind": "area", "display": "Lake District (area)"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        data = json.loads(opener.open(req, timeout=5).read())
        assert data["status"] == "ok"
        assert data["active_filter"] == {"names": "Lake District (area)", "count": 2}
        lake_ids = {srv._httpd.entry_id_by_path[scafell.path], srv._httpd.entry_id_by_path[keswick.path]}
        for _ in range(6):
            state = json.loads(opener.open(f"http://127.0.0.1:{srv.port}/api/next", timeout=5).read())
            assert state["id"] in lake_ids
    finally:
        srv.stop()
