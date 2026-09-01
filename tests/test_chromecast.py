import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from photo_slideshow import chromecast as cc
from photo_slideshow.chromecast import CastSession, render_captioned_image
from photo_slideshow.indexer import PhotoEntry


# -- render_captioned_image --------------------------------------------------

def test_render_captioned_image_returns_valid_jpeg(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (800, 600), color=(50, 100, 150)).save(photo)
    entry = PhotoEntry(path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=800, height=600)

    result = render_captioned_image(entry, "Paris, France · March 5, 2020")

    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"
    assert img.size == (800, 600)


def test_render_captioned_image_downscales_oversized_source(tmp_path):
    photo = tmp_path / "big.jpg"
    Image.new("RGB", (4000, 2000), color=(10, 20, 30)).save(photo)
    entry = PhotoEntry(path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=4000, height=2000)

    result = render_captioned_image(entry, "")

    img = Image.open(io.BytesIO(result))
    assert max(img.size) == cc.MAX_DIMENSION
    assert img.size[0] / img.size[1] == pytest.approx(2.0, abs=0.01)


def test_render_captioned_image_applies_rotation(tmp_path):
    photo = tmp_path / "landscape.jpg"
    Image.new("RGB", (800, 600), color=(50, 100, 150)).save(photo)
    entry = PhotoEntry(path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=800, height=600)

    unrotated = Image.open(io.BytesIO(render_captioned_image(entry, "", rotation=0)))
    rotated = Image.open(io.BytesIO(render_captioned_image(entry, "", rotation=90)))

    assert unrotated.size == (800, 600)
    assert rotated.size == (600, 800), "90 deg rotation should swap width/height"


def test_render_captioned_image_uses_video_still_frame(tmp_path):
    still = tmp_path / "still.jpg"
    Image.new("RGB", (400, 300), color=(1, 2, 3)).save(still)
    entry = PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path=str(still), is_video=True,
    )

    result = render_captioned_image(entry, "caption")
    img = Image.open(io.BytesIO(result))
    assert img.size == (400, 300)


# -- CastSession --------------------------------------------------------------

def _fake_chromecast():
    cast = MagicMock()
    cast.media_controller = MagicMock()
    return cast


def test_start_success_updates_status_and_wires_server():
    session = CastSession(port=0)
    cast = _fake_chromecast()
    browser = MagicMock()

    with patch.object(cc.pychromecast, "get_listed_chromecasts", return_value=([cast], browser)):
        statuses = []
        session.status_changed.connect(statuses.append)
        session._start_worker("Living Room TV")

    assert statuses[0] == "Connecting to Living Room TV…"
    assert statuses[-1] == "Casting to Living Room TV"
    assert session._cast is cast
    assert session._server is not None
    cast.wait.assert_called_once()

    session.stop()


def test_start_device_not_found():
    session = CastSession(port=0)
    browser = MagicMock()

    with patch.object(cc.pychromecast, "get_listed_chromecasts", return_value=([], browser)):
        statuses = []
        session.status_changed.connect(statuses.append)
        session._start_worker("Nonexistent TV")

    assert "not found" in statuses[-1]
    assert session._cast is None
    browser.stop_discovery.assert_called_once()


def test_push_before_connected_is_sent_once_start_completes():
    """push() called while still discovering/connecting must not be lost -
    start() picks up whatever the latest pending push was."""
    session = CastSession(port=0)
    cast = _fake_chromecast()
    browser = MagicMock()

    session.push(b"queued-before-connect")  # _cast/_server are still None here
    cast.media_controller.play_media.assert_not_called()

    with patch.object(cc.pychromecast, "get_listed_chromecasts", return_value=([cast], browser)):
        session._start_worker("TV")

    cast.media_controller.play_media.assert_called_once()
    assert cast.media_controller.play_media.call_args.args[1] == "image/jpeg"

    session.stop()


def test_push_sends_distinct_url_each_time():
    session = CastSession(port=0)
    cast = _fake_chromecast()
    browser = MagicMock()

    with patch.object(cc.pychromecast, "get_listed_chromecasts", return_value=([cast], browser)):
        session._start_worker("TV")

    session._push_worker(b"jpeg-bytes-1")
    session._push_worker(b"jpeg-bytes-2")

    urls = [call.args[0] for call in cast.media_controller.play_media.call_args_list]
    assert len(urls) == 2
    assert urls[0] != urls[1]
    assert all(u.endswith(".jpg") for u in urls)
    for call in cast.media_controller.play_media.call_args_list:
        assert call.args[1] == "image/jpeg"

    session.stop()


def test_push_before_start_is_a_noop():
    session = CastSession(port=0)
    session._push_worker(b"data")  # no server/cast set up yet - must not raise


def test_stop_is_safe_without_start():
    session = CastSession(port=0)
    session.stop()  # must not raise or hang


def test_stop_after_start_tears_everything_down():
    session = CastSession(port=0)
    cast = _fake_chromecast()
    browser = MagicMock()

    with patch.object(cc.pychromecast, "get_listed_chromecasts", return_value=([cast], browser)):
        session._start_worker("TV")

    session.stop()

    cast.media_controller.stop.assert_called_once()
    cast.quit_app.assert_called_once()
    browser.stop_discovery.assert_called_once()
    assert session._cast is None
    assert session._server is None


def test_no_pychromecast_reports_unavailable():
    session = CastSession(port=0)
    with patch.object(cc, "_HAVE_PYCHROMECAST", False):
        statuses = []
        session.status_changed.connect(statuses.append)
        session._start_worker("TV")

    assert "not installed" in statuses[-1]
