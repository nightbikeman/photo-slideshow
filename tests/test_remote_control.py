import json
import urllib.error
import urllib.request

import pytest

from photo_slideshow.remote_control import RemoteControlServer


@pytest.fixture
def server(qapp):
    srv = RemoteControlServer(port=0)
    srv.start()
    yield srv
    srv.stop()


def _get(path: str, port: int):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5)


def _post(path: str, port: int):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")
    return urllib.request.urlopen(req, timeout=5)


def _post_json(path: str, port: int, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=5)


def test_index_page_has_all_buttons(server):
    resp = _get("/", server.port)
    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("text/html")
    body = resp.read().decode("utf-8")
    for action in ("next", "prev", "pause", "rotate", "cast", "quit"):
        assert f'data-action="{action}"' in body
    assert 'data-action="help"' not in body  # no help button on the remote page


def test_status_reflects_set_state(server):
    server.set_state(paused=True, casting=False, cast_available=True)
    resp = _get("/status", server.port)
    assert resp.status == 200
    assert json.loads(resp.read()) == {
        "paused": True, "casting": False, "cast_available": True,
        "active_filter": None, "active_filter_count": None,
    }


def test_post_command_emits_signal_and_returns_state(server, qapp):
    received = []
    server.command.connect(received.append)
    server.set_state(paused=False, casting=False, cast_available=True)

    resp = _post("/cmd/next", server.port)
    assert resp.status == 200
    assert json.loads(resp.read())["cast_available"] is True
    qapp.processEvents()
    assert received == ["next"]


def test_post_unknown_action_404s(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post("/cmd/bogus", server.port)
    assert exc_info.value.code == 404


def test_get_unknown_path_404s(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get("/nope", server.port)
    assert exc_info.value.code == 404


def test_stop_is_safe_without_start(qapp):
    srv = RemoteControlServer(port=0)
    srv.stop()  # must not raise or hang


def test_words_reflects_set_words(server):
    resp = _get("/words", server.port)
    assert json.loads(resp.read()) == {"words": []}

    server.set_words([{"label": "beach", "kind": "scene", "count": 6949, "display": "beach"}])
    resp = _get("/words", server.port)
    assert json.loads(resp.read()) == {"words": [{"label": "beach", "kind": "scene", "count": 6949, "display": "beach"}]}


def test_post_filter_with_word_emits_signal(server, qapp):
    received = []
    server.filter_selected.connect(received.append)

    resp = _post_json("/filter", server.port, {"word": "beach"})
    assert resp.status == 200
    qapp.processEvents()
    assert received == ["beach"]


def test_post_filter_with_empty_body_emits_clear(server, qapp):
    received = []
    server.filter_selected.connect(received.append)

    resp = _post_json("/filter", server.port)
    assert resp.status == 200
    qapp.processEvents()
    assert received == [""]


def test_build_url_contains_port(qapp):
    srv = RemoteControlServer(port=0)
    try:
        url = srv.build_url()
        assert url.startswith("http://")
        assert f":{srv.port}/" in url
    finally:
        srv.stop()
