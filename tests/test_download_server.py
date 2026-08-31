import time
import urllib.error
import urllib.request

import pytest

from photo_slideshow.download_server import DownloadServer


@pytest.fixture
def server():
    srv = DownloadServer(port=0)
    srv.start()
    yield srv
    srv.stop()


def _fetch(url: str) -> urllib.request.addinfourl:
    return urllib.request.urlopen(url, timeout=5)


def test_valid_token_downloads_file_once(server, tmp_path):
    photo = tmp_path / "IMG_1234.jpg"
    photo.write_bytes(b"fake jpeg bytes")

    token = server.issue_token(str(photo), ttl_seconds=60)
    url = f"http://127.0.0.1:{server.port}/d/{token}"

    resp = _fetch(url)
    assert resp.status == 200
    assert resp.read() == b"fake jpeg bytes"
    assert 'filename="IMG_1234.jpg"' in resp.headers["Content-Disposition"]
    assert resp.headers["Content-Type"] == "image/jpeg"

    # single-use: a second fetch of the same token must fail
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _fetch(url)
    assert exc_info.value.code == 410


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

    resp_a = _fetch(f"http://127.0.0.1:{server.port}/d/{token_a}")
    assert resp_a.read() == b"AAA"
    resp_b = _fetch(f"http://127.0.0.1:{server.port}/d/{token_b}")
    assert resp_b.read() == b"BBB"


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
