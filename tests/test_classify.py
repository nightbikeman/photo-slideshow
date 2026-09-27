import time
from unittest.mock import MagicMock, patch

from photo_slideshow.classify import ClassifyService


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


CATEGORIES_PAYLOAD = {
    "scene": [{"label": "beach", "count": 6949}, {"label": "sky", "count": 5439}],
    "object": [{"label": "person", "count": 55239}],
    "face": [{"label": None, "count": 26136}, {"label": "Steve", "count": 1548}],
}


def test_categories_loaded_excludes_null_face_and_sorts_by_count(qapp):
    with patch("photo_slideshow.classify.requests.get", return_value=_fake_response(CATEGORIES_PAYLOAD)) as mock_get:
        service = ClassifyService("192.168.1.109", 8095)
        try:
            loaded = []
            service.categories_loaded.connect(lambda suggestions: loaded.append(suggestions))

            assert service.cached_categories() is None
            service.ensure_categories_loading()
            assert _wait_for(lambda: loaded, qapp)

            suggestions = loaded[0]
            assert [s.label for s in suggestions] == ["person", "beach", "sky", "Steve"]
            assert all(s.label is not None for s in suggestions)
            steve = next(s for s in suggestions if s.label == "Steve")
            assert steve.kind == "face"
            assert steve.display == "Steve (face)"
            assert mock_get.call_count == 1
        finally:
            service.stop()


def test_is_busy_reflects_categories_fetch(qapp):
    with patch("photo_slideshow.classify.requests.get", return_value=_fake_response(CATEGORIES_PAYLOAD)):
        service = ClassifyService("192.168.1.109", 8095)
        try:
            assert service.is_busy() is False

            service.ensure_categories_loading()
            assert service.is_busy() is True
            assert _wait_for(lambda: not service.is_busy(), qapp)
        finally:
            service.stop()


def test_ensure_categories_loading_is_idempotent(qapp):
    with patch("photo_slideshow.classify.requests.get", return_value=_fake_response(CATEGORIES_PAYLOAD)) as mock_get:
        service = ClassifyService("192.168.1.109", 8095)
        try:
            service.ensure_categories_loading()
            service.ensure_categories_loading()  # already pending - must not enqueue a second fetch
            assert _wait_for(lambda: service.cached_categories() is not None, qapp)

            service.ensure_categories_loading()  # already loaded - must not re-fetch
            qapp.processEvents()
            time.sleep(0.1)
            qapp.processEvents()
            assert mock_get.call_count == 1
        finally:
            service.stop()


def test_lookup_filter_paginates_until_short_page_then_caches(qapp):
    page1 = _fake_response({"photos": [{"path": f"Pictures/{i}.jpg", "filename": f"{i}.jpg"} for i in range(500)]})
    page2 = _fake_response({"photos": [{"path": "Pictures/500.jpg", "filename": "500.jpg"}]})

    with patch("photo_slideshow.classify.requests.get", side_effect=[page1, page2]) as mock_get:
        service = ClassifyService("192.168.1.109", 8095)
        try:
            resolved = []
            service.filter_resolved.connect(lambda label, paths: resolved.append((label, paths)))

            assert service.lookup_filter("person") is None  # miss: enqueued, not resolved yet
            assert _wait_for(lambda: resolved, qapp)

            label, paths = resolved[0]
            assert label == "person"
            assert len(paths) == 501
            assert "Pictures/0.jpg" in paths
            assert mock_get.call_count == 2

            mock_get.reset_mock()
            cached = service.lookup_filter("person")
            assert cached is not None and len(cached) == 501
            mock_get.assert_not_called()
        finally:
            service.stop()


def test_categories_fetch_error_reports_without_crashing(qapp):
    import requests as requests_module

    with patch("photo_slideshow.classify.requests.get", side_effect=requests_module.ConnectionError("refused")):
        service = ClassifyService("192.168.1.109", 8095)
        try:
            errors = []
            service.categories_failed.connect(lambda message: errors.append(message))

            service.ensure_categories_loading()
            assert _wait_for(lambda: errors, qapp)
            assert service.cached_categories() is None  # nothing cached - retryable
        finally:
            service.stop()


def test_filter_fetch_error_reports_without_crashing(qapp):
    import requests as requests_module

    with patch("photo_slideshow.classify.requests.get", side_effect=requests_module.ConnectionError("refused")):
        service = ClassifyService("192.168.1.109", 8095)
        try:
            errors = []
            service.filter_failed.connect(lambda label, message: errors.append((label, message)))

            service.lookup_filter("beach")
            assert _wait_for(lambda: errors, qapp)
            assert errors[0][0] == "beach"
            assert service.lookup_filter("beach") is None  # nothing cached - retryable
        finally:
            service.stop()


def test_video_exclusions_unions_paths_across_categories_and_pages(qapp):
    beach_page1 = _fake_response({"videos": [{"path": f"Videos/{i}.mp4", "filename": f"{i}.mp4"} for i in range(500)]})
    beach_page2 = _fake_response({"videos": [{"path": "Videos/500.mp4", "filename": "500.mp4"}]})
    party_page = _fake_response({"videos": [{"path": "Videos/party.mp4", "filename": "party.mp4"}]})

    with patch(
        "photo_slideshow.classify.requests.get", side_effect=[beach_page1, beach_page2, party_page]
    ) as mock_get:
        service = ClassifyService("192.168.1.109", 8095, ["beach", "party"])
        try:
            loaded = []
            service.video_exclusions_loaded.connect(lambda paths: loaded.append(paths))

            assert service.cached_video_exclusions() is None
            service.ensure_video_exclusions_loading()
            assert _wait_for(lambda: loaded, qapp)

            exclusions = loaded[0]
            assert len(exclusions) == 502
            assert "Videos/0.mp4" in exclusions
            assert "Videos/party.mp4" in exclusions
            assert mock_get.call_count == 3
            assert service.cached_video_exclusions() == exclusions
        finally:
            service.stop()


def test_ensure_video_exclusions_loading_noop_without_configured_categories(qapp):
    with patch("photo_slideshow.classify.requests.get") as mock_get:
        service = ClassifyService("192.168.1.109", 8095)  # no video_exclude_categories
        try:
            service.ensure_video_exclusions_loading()
            qapp.processEvents()
            time.sleep(0.1)
            qapp.processEvents()
            assert service.cached_video_exclusions() is None
            mock_get.assert_not_called()
        finally:
            service.stop()


def test_video_exclusions_fetch_error_reports_without_crashing(qapp):
    import requests as requests_module

    with patch("photo_slideshow.classify.requests.get", side_effect=requests_module.ConnectionError("refused")):
        service = ClassifyService("192.168.1.109", 8095, ["beach"])
        try:
            errors = []
            service.video_exclusions_failed.connect(lambda message: errors.append(message))

            service.ensure_video_exclusions_loading()
            assert _wait_for(lambda: errors, qapp)
            assert service.cached_video_exclusions() is None  # nothing cached - retryable
        finally:
            service.stop()
