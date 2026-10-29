import json
import time
from unittest.mock import MagicMock, patch

from photo_slideshow.prefs_client import PrefsClient, load_remote_prefs


def _fake_response(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# -- PrefsClient.get_all -------------------------------------------------

def test_get_all_parses_response():
    payload = {"rotations": {"a.jpg": 90, "b.jpg": 180}, "hidden": ["c.jpg"], "oriented": ["a.jpg", "d.jpg"]}
    with patch("photo_slideshow.prefs_client.requests.get", return_value=_fake_response(payload)) as mock_get:
        client = PrefsClient("192.168.1.109", 8098)
        try:
            rotations, hidden, oriented, _locations, _descriptions = client.get_all()
            assert rotations == {"a.jpg": 90, "b.jpg": 180}
            assert hidden == {"c.jpg"}
            assert oriented == {"a.jpg", "d.jpg"}
            assert mock_get.call_args.args[0] == "http://192.168.1.109:8098/prefs"
        finally:
            client.stop()


def test_get_all_parses_locations_and_descriptions():
    payload = {
        "rotations": {}, "hidden": [], "oriented": [],
        "locations": {"a.jpg": "Grandma's garden"}, "descriptions": {"a.jpg": "Tom's 5th birthday"},
    }
    with patch("photo_slideshow.prefs_client.requests.get", return_value=_fake_response(payload)):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            prefs = client.get_all()
        finally:
            client.stop()
    assert prefs.locations == {"a.jpg": "Grandma's garden"}
    assert prefs.descriptions == {"a.jpg": "Tom's 5th birthday"}


def test_get_all_tolerates_an_older_service_without_locations():
    payload = {"rotations": {"a.jpg": 90}, "hidden": [], "oriented": []}
    with patch("photo_slideshow.prefs_client.requests.get", return_value=_fake_response(payload)):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            prefs = client.get_all()
        finally:
            client.stop()
    assert prefs.locations == {}
    assert prefs.descriptions == {}


def test_get_all_raises_on_request_failure():
    import requests as requests_module

    with patch("photo_slideshow.prefs_client.requests.get", side_effect=requests_module.ConnectionError("refused")):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            try:
                client.get_all()
                assert False, "expected an exception"
            except requests_module.ConnectionError:
                pass
        finally:
            client.stop()


# -- PrefsClient.patch (background, fire-and-forget) ---------------------

def test_patch_sends_a_background_request_with_the_given_fields():
    with patch("photo_slideshow.prefs_client.requests.patch", return_value=MagicMock()) as mock_patch:
        client = PrefsClient("192.168.1.109", 8098)
        try:
            client.patch("Pictures/a.jpg", rotation_degrees=90, hidden=False)
            assert _wait_for(lambda: mock_patch.called)
            args, kwargs = mock_patch.call_args
            assert args[0] == "http://192.168.1.109:8098/prefs/Pictures/a.jpg"
            assert kwargs["json"] == {"rotation_degrees": 90, "hidden": False}
        finally:
            client.stop()


def test_patch_url_encodes_special_characters_but_keeps_slashes():
    with patch("photo_slideshow.prefs_client.requests.patch", return_value=MagicMock()) as mock_patch:
        client = PrefsClient("192.168.1.109", 8098)
        try:
            client.patch("Screenshots/Screenshot (73).png", hidden=True)
            assert _wait_for(lambda: mock_patch.called)
            assert mock_patch.call_args.args[0] == "http://192.168.1.109:8098/prefs/Screenshots/Screenshot%20%2873%29.png"
        finally:
            client.stop()


def test_patch_failure_is_swallowed_not_raised():
    import requests as requests_module

    with patch("photo_slideshow.prefs_client.requests.patch", side_effect=requests_module.ConnectionError("refused")) as mock_patch:
        client = PrefsClient("192.168.1.109", 8098)
        try:
            client.patch("a.jpg", hidden=True)
            assert _wait_for(lambda: mock_patch.called)
            time.sleep(0.1)  # give the worker a moment past the call - it must not crash the thread
            assert client._thread.is_alive()
        finally:
            client.stop()


# -- load_remote_prefs (cache-fallback wrapper) ---------------------------

def test_load_remote_prefs_success_writes_cache(tmp_path):
    cache_path = tmp_path / "photo-prefs.json"
    payload = {"rotations": {"a.jpg": 90}, "hidden": ["b.jpg"], "oriented": ["a.jpg"]}
    with patch("photo_slideshow.prefs_client.requests.get", return_value=_fake_response(payload)):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            rotations, hidden, oriented, _locations, _descriptions = load_remote_prefs(client, cache_path)
        finally:
            client.stop()

    assert rotations == {"a.jpg": 90}
    assert hidden == {"b.jpg"}
    assert oriented == {"a.jpg"}
    on_disk = json.loads(cache_path.read_text())
    assert on_disk["rotations"] == {"a.jpg": 90}
    assert on_disk["hidden"] == ["b.jpg"]


def test_load_remote_prefs_falls_back_to_cache_on_failure(tmp_path):
    import requests as requests_module

    cache_path = tmp_path / "photo-prefs.json"
    cache_path.write_text(json.dumps({"rotations": {"old.jpg": 180}, "hidden": [], "oriented": []}))

    with patch("photo_slideshow.prefs_client.requests.get", side_effect=requests_module.ConnectionError("refused")):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            rotations, hidden, oriented, _locations, _descriptions = load_remote_prefs(client, cache_path)
        finally:
            client.stop()

    assert rotations == {"old.jpg": 180}
    assert hidden == set()
    assert oriented == set()


def test_load_remote_prefs_empty_defaults_when_unreachable_and_no_cache(tmp_path):
    import requests as requests_module

    cache_path = tmp_path / "photo-prefs.json"  # doesn't exist

    with patch("photo_slideshow.prefs_client.requests.get", side_effect=requests_module.ConnectionError("refused")):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            rotations, hidden, oriented, _locations, _descriptions = load_remote_prefs(client, cache_path)
        finally:
            client.stop()

    assert rotations == {}
    assert hidden == set()
    assert oriented == set()


def test_load_remote_prefs_caches_and_falls_back_to_locations_and_descriptions(tmp_path):
    import requests as requests_module

    cache_path = tmp_path / "photo-prefs.json"
    payload = {
        "rotations": {}, "hidden": [], "oriented": [],
        "locations": {"a.jpg": "Leeds"}, "descriptions": {"a.jpg": "First day at school"},
    }
    with patch("photo_slideshow.prefs_client.requests.get", return_value=_fake_response(payload)):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            load_remote_prefs(client, cache_path)
        finally:
            client.stop()

    with patch("photo_slideshow.prefs_client.requests.get", side_effect=requests_module.ConnectionError("refused")):
        client = PrefsClient("192.168.1.109", 8098)
        try:
            prefs = load_remote_prefs(client, cache_path)
        finally:
            client.stop()

    assert prefs.locations == {"a.jpg": "Leeds"}
    assert prefs.descriptions == {"a.jpg": "First day at school"}
