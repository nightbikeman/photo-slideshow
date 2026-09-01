import base64
import time
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest

from photo_slideshow import download_server as ds
from photo_slideshow.download_server import DownloadServer


@pytest.fixture
def server():
    srv = DownloadServer(port=0)
    srv.start()
    yield srv
    srv.stop()


def _fetch(url: str) -> urllib.request.addinfourl:
    return urllib.request.urlopen(url, timeout=5)


def _extract_data_uri_bytes(html: str) -> bytes:
    marker = "data:image/jpeg;base64,"
    start = html.index(marker) + len(marker)
    end = html.index('"', start)
    return base64.b64decode(html[start:end])


def test_valid_image_token_serves_landing_page_with_embedded_photo(server, tmp_path):
    photo = tmp_path / "IMG_1234.jpg"
    photo.write_bytes(b"fake jpeg bytes")

    token = server.issue_token(str(photo), ttl_seconds=60)
    url = f"http://127.0.0.1:{server.port}/d/{token}"

    resp = _fetch(url)
    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("text/html")
    html = resp.read().decode("utf-8")

    # the photo is embedded directly in the one HTML response (works with
    # iOS Safari's long-press "Save Image" flow, unlike a forced download)
    assert _extract_data_uri_bytes(html) == b"fake jpeg bytes"
    assert 'download="IMG_1234.jpg"' in html
    assert "Add to Photos" in html

    # single-use: a second fetch of the same token must fail
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _fetch(url)
    assert exc_info.value.code == 410


def test_video_token_still_streams_as_a_plain_attachment(server, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake mp4 bytes")

    token = server.issue_token(str(video), ttl_seconds=60)
    resp = _fetch(f"http://127.0.0.1:{server.port}/d/{token}")

    assert resp.status == 200
    assert resp.read() == b"fake mp4 bytes"
    assert 'filename="clip.mp4"' in resp.headers["Content-Disposition"]
    assert resp.headers["Content-Type"] == "video/mp4"


def test_oversized_image_falls_back_to_attachment(server, tmp_path):
    photo = tmp_path / "huge.jpg"
    photo.write_bytes(b"x" * 1000)

    with patch.object(ds, "MAX_INLINE_BYTES", 500):  # smaller than the fixture file
        token = server.issue_token(str(photo), ttl_seconds=60)
        resp = _fetch(f"http://127.0.0.1:{server.port}/d/{token}")

    assert resp.status == 200
    assert resp.read() == b"x" * 1000
    assert 'filename="huge.jpg"' in resp.headers["Content-Disposition"]


def test_unknown_token_404s(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _fetch(f"http://127.0.0.1:{server.port}/d/not-a-real-token")
    assert exc_info.value.code == 404


def test_expired_token_410s(server, tmp_path):
    photo = tmp_path / "old.jpg"
    photo.write_bytes(b"stale")
    token = server.issue_token(str(photo), ttl_seconds=0.05)
    time.sleep(0.15)

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _fetch(f"http://127.0.0.1:{server.port}/d/{token}")
    assert exc_info.value.code == 410


def test_missing_file_on_disk_404s(server):
    token = server.issue_token("/nonexistent/path/gone.jpg", ttl_seconds=60)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _fetch(f"http://127.0.0.1:{server.port}/d/{token}")
    assert exc_info.value.code == 404


def test_different_photos_get_independent_tokens(server, tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    a.write_bytes(b"AAA")
    b.write_bytes(b"BBB")
    token_a = server.issue_token(str(a), ttl_seconds=60)
    token_b = server.issue_token(str(b), ttl_seconds=60)
    assert token_a != token_b

    html_a = _fetch(f"http://127.0.0.1:{server.port}/d/{token_a}").read().decode("utf-8")
    assert _extract_data_uri_bytes(html_a) == b"AAA"
    html_b = _fetch(f"http://127.0.0.1:{server.port}/d/{token_b}").read().decode("utf-8")
    assert _extract_data_uri_bytes(html_b) == b"BBB"


def test_build_url_contains_port_and_token():
    server = DownloadServer(port=0)
    server.start()
    try:
        token = server.issue_token("/some/path.jpg", ttl_seconds=60)
        url = server.build_url(token)
        assert url.startswith("http://")
        assert f":{server.port}/d/{token}" in url
    finally:
        server.stop()
