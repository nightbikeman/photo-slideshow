import io
import json
import time
from datetime import time as dt_time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QLineEdit

from photo_slideshow import app as app_mod
from photo_slideshow.app import Playlist, SlideshowWindow, _clamp_label_position, _rotate_point, load_pixmap
from photo_slideshow.classify import Suggestion
from photo_slideshow.indexer import PhotoEntry, format_date
from photo_slideshow.inference import InferenceResult
from photo_slideshow.orientation import OrientationResult
from photo_slideshow.prefs import load_prefs


def _entries(n=5) -> list[PhotoEntry]:
    return [
        PhotoEntry(path=f"/photos/{i}.jpg", mtime=0, size=0, taken_ts=1000.0 + i, lat=None, lon=None)
        for i in range(n)
    ]


def _press(win, key):
    win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))


def _fake_response(city="Testville", country="Testland"):
    resp = MagicMock(ok=True)
    resp.json.return_value = {"address": {"city": city, "country": country}}
    return resp


@pytest.fixture
def window(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(),
            interval_ms=100_000,
            fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False,  # most tests here have nothing to do with downloads; see test_download_qr.py-style tests below for that
            remote_control_enabled=False,  # ditto for the remote control server; see the dedicated tests below
        )
        yield win
        win.close()


# -- image loading -----------------------------------------------------

def test_load_pixmap_returns_the_raw_undecorated_frame(qapp, tmp_path):
    """load_pixmap itself no longer applies EXIF orientation (or anything
    else) - it always returns the frame exactly as decoded, whether that
    came from a local read or (see the resize_client tests below) a remote
    fetch, so both sources are interchangeable to the pixmap cache. EXIF +
    manual rotation are combined and applied once, later, in
    _apply_pixmap - see test_apply_pixmap_combines_exif_and_manual_rotation."""
    import piexif

    path = tmp_path / "sideways.jpg"
    Image.new("RGB", (100, 50), color=(200, 50, 50)).save(
        path, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}})
    )

    pixmap = load_pixmap(str(path))
    assert pixmap is not None and not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (100, 50)


def test_load_pixmap_uses_resize_client_when_given_and_not_a_video(qapp, tmp_path):
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (100, 50)).save(path)
    entry = PhotoEntry(path=str(path), mtime=0, size=0, taken_ts=None, lat=None, lon=None)

    calls = []

    class _FakeResizeClient:
        def render(self, entry, caption, rotation, correct_exif=True):
            calls.append((entry.path, caption, rotation, correct_exif))
            buf = __import__("io").BytesIO()
            Image.new("RGB", (30, 20)).save(buf, format="PNG")
            return buf.getvalue()

    pixmap = load_pixmap(str(path), entry, _FakeResizeClient())
    assert calls == [(str(path), "", 0, False)]
    assert (pixmap.width(), pixmap.height()) == (30, 20)


def test_load_pixmap_falls_back_to_local_when_resize_client_fails(qapp, tmp_path):
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (100, 50)).save(path)
    entry = PhotoEntry(path=str(path), mtime=0, size=0, taken_ts=None, lat=None, lon=None)

    class _FailingResizeClient:
        def render(self, entry, caption, rotation, correct_exif=True):
            raise ConnectionError("fedora is down")

    pixmap = load_pixmap(str(path), entry, _FailingResizeClient())
    assert pixmap is not None and not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (100, 50)


def test_load_pixmap_uses_resize_client_for_videos_too(qapp, tmp_path):
    """A video's still-frame thumbnail is only resolvable by the resize
    service in remote-library mode (see resize_client.py's
    build_identity_relative_path_map) - load_pixmap itself doesn't know
    which mode it's in, so it always tries resize_client and leaves the
    "can this be resolved" decision to ResizeClient.render's own KeyError."""
    still = tmp_path / "still.jpg"
    Image.new("RGB", (100, 50)).save(still)
    entry = PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path=str(still), is_video=True,
    )

    calls = []

    class _FakeResizeClient:
        def render(self, entry, caption, rotation, correct_exif=True):
            calls.append((entry.path, caption, rotation, correct_exif))
            buf = __import__("io").BytesIO()
            Image.new("RGB", (30, 20)).save(buf, format="PNG")
            return buf.getvalue()

    pixmap = load_pixmap(str(still), entry, _FakeResizeClient())
    assert calls == [(str(tmp_path / "clip.mp4"), "", 0, False)]
    assert (pixmap.width(), pixmap.height()) == (30, 20)


def test_load_pixmap_falls_back_to_local_for_videos_when_unresolvable(qapp, tmp_path):
    """Outside remote-library mode, ResizeClient.render can't resolve a
    video's (machine-local) thumbnail and raises - load_pixmap must fall
    back to reading it locally, same as any other resize_client failure."""
    still = tmp_path / "still.jpg"
    Image.new("RGB", (100, 50)).save(still)
    entry = PhotoEntry(
        path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path=str(still), is_video=True,
    )

    class _FailingResizeClient:
        def render(self, *a, **k):
            raise KeyError(still)

    pixmap = load_pixmap(str(still), entry, _FailingResizeClient())
    assert pixmap is not None and not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (100, 50)


def test_apply_pixmap_combines_exif_and_manual_rotation(window):
    """_apply_pixmap is now the single place EXIF orientation and the
    manual 'r'-key rotation are combined - the same formula _render_faces
    already uses - regardless of where the raw pixmap came from. Uses a
    square window so KeepAspectRatio scaling can't mask a 90-degree
    rotation's width/height swap the way a differently-shaped window might."""
    window.resize(2000, 2000)
    entry = PhotoEntry(
        path="/photos/sideways.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None, exif_orientation=1,
    )
    window.current_entry = entry
    raw = QPixmap(100, 50)  # landscape source

    window.rotation_by_path[entry.path] = 0
    window._apply_pixmap(raw)
    unrotated = window.image_label.pixmap()
    assert unrotated.width() > unrotated.height()

    window.rotation_by_path[entry.path] = 90
    window._apply_pixmap(raw)
    rotated = window.image_label.pixmap()
    assert rotated.height() > rotated.width()

    # Now prove EXIF orientation alone (no manual rotation) has the same effect.
    window.rotation_by_path[entry.path] = 0
    entry.exif_orientation = 6
    window._apply_pixmap(raw)
    exif_rotated = window.image_label.pixmap()
    assert exif_rotated.height() > exif_rotated.width()

    # And that EXIF (+90) + manual (+90) combine to 180 - back to landscape.
    window.rotation_by_path[entry.path] = 90
    window._apply_pixmap(raw)
    combined = window.image_label.pixmap()
    assert combined.width() > combined.height()


def test_display_self_corrects_once_a_racing_preload_finishes(qapp, tmp_path):
    """Regression test: navigating to a photo whose background preload was
    already in flight (e.g. from rapid arrow-key presses outrunning the
    single-photo-ahead preload) used to permanently show "(could not load
    image)" - _show_entry() would see it as neither cached nor eligible for
    a fresh synchronous load, and nothing ever revisited the display once
    the in-flight preload actually completed. Only navigating away and
    back "fixed" it, by which point the preload had finished."""
    entries = _entries_with_real_images(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            target = next(e for e in entries if e is not win.current_entry)
            display_path = target.path
            win._pixmap_cache.pop(display_path, None)
            win._inflight_preloads.add(display_path)  # simulate a still-running background preload

            win._advance(target, animate=False)
            assert "Loading" in win.image_label.text()

            real_pixmap = load_pixmap(display_path)
            win._on_preloaded(display_path, real_pixmap)

            assert win.image_label.text() == ""
            assert win.image_label.pixmap() is not None and not win.image_label.pixmap().isNull()
        finally:
            win.close()


# -- Playlist ---------------------------------------------------------------

def test_playlist_never_repeats_across_reshuffle_boundary():
    entries = _entries(3)
    playlist = Playlist(entries)
    seen = [playlist.next() for _ in range(200)]
    for a, b in zip(seen, seen[1:]):
        assert a is not b


def test_playlist_visits_every_entry_each_cycle():
    entries = _entries(5)
    playlist = Playlist(entries)
    first_cycle = {id(playlist.next()) for _ in range(5)}
    assert first_cycle == {id(e) for e in entries}


def test_playlist_remove_excludes_entry_from_future_cycles():
    entries = _entries(5)
    playlist = Playlist(entries)
    victim = entries[2]

    playlist.remove(victim)

    seen = {id(playlist.next()) for _ in range(200)}
    assert id(victim) not in seen
    assert seen == {id(e) for e in entries if e is not victim}


def test_playlist_remove_of_unseen_entry_does_not_disturb_position():
    """Removing an entry ahead of the current position in the shuffle order
    must not shift `next()` onto an entry that was already shown this
    cycle, or skip one that hasn't been shown yet."""
    entries = _entries(6)
    playlist = Playlist(entries)
    first = playlist.next()
    remaining = [e for e in entries if e is not first]
    victim = remaining[0]

    playlist.remove(victim)

    rest = [playlist.next() for _ in range(4)]
    assert victim not in rest
    assert {id(e) for e in rest} == {id(e) for e in remaining if e is not victim}


# -- keyboard controls --------------------------------------------------

def test_right_and_left_navigate(window):
    start = window.current_entry
    _press(window, Qt.Key.Key_Right)
    after_right = window.current_entry
    assert after_right is not start

    _press(window, Qt.Key.Key_Left)
    assert window.current_entry is start


def test_space_toggles_pause_and_shows_badge(window):
    assert window.pause_label.isVisible() is False
    _press(window, Qt.Key.Key_Space)
    assert window.timer.isActive() is False
    assert window.pause_label.isVisible() is True

    _press(window, Qt.Key.Key_Space)
    assert window.timer.isActive() is True
    assert window.pause_label.isVisible() is False


def test_navigation_while_paused_does_not_resume_timer(window):
    _press(window, Qt.Key.Key_Space)  # pause
    before = window.current_entry
    _press(window, Qt.Key.Key_Right)
    assert window.current_entry is not before
    assert window.timer.isActive() is False


def test_escape_asks_for_confirmation_before_quitting(window):
    with patch(
        "photo_slideshow.app.QMessageBox.exec",
        return_value=app_mod.QMessageBox.StandardButton.No,
    ) as mock_exec:
        _press(window, Qt.Key.Key_Escape)
        assert mock_exec.called
        assert window.timer.isActive() is True  # declined - timer resumes, window stays open


def test_quit_dialog_has_readable_colors(window):
    """Regression test: a plain QMessageBox.question() inherited the
    window's black background with Qt's default black text."""
    seen = {}

    def fake_exec(box):
        seen["stylesheet"] = box.styleSheet()
        return app_mod.QMessageBox.StandardButton.No

    with patch("photo_slideshow.app.QMessageBox.exec", fake_exec):
        _press(window, Qt.Key.Key_Escape)
    assert "QLabel { color: white" in seen["stylesheet"]
    assert "QPushButton { color: white" in seen["stylesheet"]


def test_q_key_quits_when_confirmed(window):
    with patch(
        "photo_slideshow.app.QMessageBox.exec",
        return_value=app_mod.QMessageBox.StandardButton.Yes,
    ):
        with patch.object(window, "close") as mock_close:
            _press(window, Qt.Key.Key_Q)
            mock_close.assert_called_once()


def test_i_key_toggles_exif_panel_and_pauses_timer(window):
    assert window.exif_panel.isVisible() is False

    _press(window, Qt.Key.Key_I)
    assert window.exif_panel.isVisible() is True
    assert window.timer.isActive() is False
    assert window.current_entry.path in window.exif_content.text()

    before_text = window.exif_content.text()
    _press(window, Qt.Key.Key_Right)
    assert window.exif_content.text() != before_text, "panel should update to the newly-shown photo"
    assert window.timer.isActive() is False, "still inspecting, should not auto-resume"

    _press(window, Qt.Key.Key_I)
    assert window.exif_panel.isVisible() is False
    assert window.timer.isActive() is True


def test_get_metadata_dump_uses_resize_client_for_photos(window):
    entry = window.current_entry

    class _FakeResizeClient:
        def get_exif(self, e):
            return [("Make", "FakeCam")]

        def get_video_metadata(self, e):
            raise AssertionError("should not be called for a photo")

    window.resize_client = _FakeResizeClient()
    assert window._get_metadata_dump(entry) == [("Make", "FakeCam")]


def test_get_metadata_dump_uses_video_metadata_for_videos(window):
    entry = PhotoEntry(path="/videos/clip.mp4", mtime=0, size=0, taken_ts=None, lat=None, lon=None, is_video=True)

    class _FakeResizeClient:
        def get_video_metadata(self, e):
            return [("format_name", "mp4")]

        def get_exif(self, e):
            raise AssertionError("should not be called for a video")

    window.resize_client = _FakeResizeClient()
    assert window._get_metadata_dump(entry) == [("format_name", "mp4")]


def test_get_metadata_dump_falls_back_locally_when_resize_client_fails(window):
    entry = window.current_entry  # /photos/0.jpg - doesn't exist on disk either

    class _FailingResizeClient:
        def get_exif(self, e):
            raise ConnectionError("fedora is down")

    window.resize_client = _FailingResizeClient()
    assert window._get_metadata_dump(entry) == []  # best-effort empty result, not a crash


# -- scene/object/face detection --------------------------------------------

def _fake_inference_responses(scenes=None, objects=None, faces=None):
    """Builds a `side_effect` callable (not a plain list) for
    `photo_slideshow.inference.requests.post`, routing by URL rather than
    call order. Necessary because `requests` is a single shared module
    object - patching `photo_slideshow.inference.requests.post` also
    patches what `photo_slideshow.orientation.requests.post` resolves to,
    since both modules just `import requests`. Every entry these tests
    build defaults to exif_orientation=1 (no EXIF tag), so app.py's
    automatic orientation guess (_maybe_guess_orientation) fires
    concurrently with any inference_host-configured window here too - a
    fixed-position list would raise StopIteration (or worse, hand a face
    detection response to the orientation guesser) depending on which
    background thread's request happens to land first."""
    scene_resp = MagicMock()
    scene_resp.raise_for_status.return_value = None
    scene_resp.json.return_value = {"scenes": scenes or []}
    analyze_resp = MagicMock()
    analyze_resp.raise_for_status.return_value = None
    analyze_resp.json.return_value = {"objects": objects or [], "faces": faces or []}
    orientation_resp = MagicMock()
    orientation_resp.raise_for_status.return_value = None
    orientation_resp.json.return_value = {"rotation_degrees": 0, "confidence": 0.0}

    def _route_by_url(url, **kwargs):
        if url.endswith("/classify-orientation"):
            return orientation_resp
        if url.endswith("/classify"):
            return scene_resp
        return analyze_resp  # /analyze

    return _route_by_url


def test_no_inference_host_means_no_service(window):
    """The `window` fixture doesn't pass inference_host."""
    assert window.inference is None
    _press(window, Qt.Key.Key_I)
    assert "Scene" not in window.exif_content.text()


def test_i_key_shows_detection_results_once_resolved(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    responses = _fake_inference_responses(
        scenes=[{"label": "beach", "confidence": 0.82}],
        objects=[{"label": "dog", "confidence": 0.9, "box": [0, 0, 1, 1]}],
        faces=[{"name": "Steve", "confidence": 0.95, "box": [0, 0, 1, 1]}],
    )
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.inference.requests.post", side_effect=responses):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            _press(win, Qt.Key.Key_I)
            assert "looking up" in win.exif_content.text()

            for _ in range(100):
                qapp.processEvents()
                if "beach" in win.exif_content.text():
                    break
                time.sleep(0.02)

            text = win.exif_content.text()
            assert "Scene: beach 82%" in text
            assert "Objects: dog 90%" in text
            assert "Faces: Steve 95%" in text
        finally:
            win.close()


def test_inference_error_shown_without_crashing(qapp, tmp_path):
    import requests as requests_module

    entries = _entries_with_real_images(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.inference.requests.post", side_effect=requests_module.ConnectionError("refused")):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            _press(win, Qt.Key.Key_I)

            for _ in range(100):
                qapp.processEvents()
                if "unavailable" in win.exif_content.text():
                    break
                time.sleep(0.02)

            assert "unavailable" in win.exif_content.text()
        finally:
            win.close()


# -- keyword filter -----------------------------------------------------

def _entries_under_pictures(tmp_path, n=3) -> list[PhotoEntry]:
    """Entries laid out like the classification service's relative
    `Pictures/...` paths, so `photo_root=tmp_path` lets filter results
    resolve back to real PhotoEntry objects."""
    pictures = tmp_path / "Pictures"
    pictures.mkdir(exist_ok=True)
    entries = []
    for i in range(n):
        p = pictures / f"{i}.jpg"
        Image.new("RGB", (64, 64), color=(100 + i, 100, 100)).save(p)
        entries.append(PhotoEntry(path=str(p), mtime=0, size=0, taken_ts=1000.0 + i, lat=None, lon=None))
    return entries


def _fake_classify_response(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


CATEGORIES_PAYLOAD = {
    "scene": [{"label": "beach", "count": 2}],
    "object": [],
    "face": [{"label": None, "count": 5}],
}


def _wait_until(predicate, qapp, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_f_key_without_inference_host_flashes_not_configured(window):
    """The `window` fixture doesn't pass inference_host."""
    assert window.classify is None
    _press(window, Qt.Key.Key_F)
    assert window.filter_panel.isVisible() is False
    assert "not configured" in window.filter_badge.text()


def test_f_key_opens_picker_and_lists_categories(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.classify.requests.get", return_value=_fake_classify_response(CATEGORIES_PAYLOAD)):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert win.filter_panel.isVisible() is True
            assert win.timer.isActive() is False

            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            text = win.filter_content.text()
            assert "All photos" in text
            assert "beach" in text
            assert "None" not in text  # the null-face "unrecognized" bucket must be excluded
        finally:
            win.close()


def test_filter_suggestions_sorted_alphabetically_not_by_count(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    payload = {
        "scene": [{"label": "zoo", "count": 100}, {"label": "art", "count": 1}],
        "object": [{"label": "mountain", "count": 50}],
        "face": [],
    }
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.classify.requests.get", return_value=_fake_classify_response(payload)):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            assert _wait_until(lambda: len(win._filter_suggestions) == 3, qapp)
            assert [s.label for s in win._filter_suggestions] == ["art", "mountain", "zoo"]
        finally:
            win.close()


def test_enter_applies_filter_and_narrows_playlist(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=[
                 _fake_classify_response(CATEGORIES_PAYLOAD),
                 _fake_classify_response({"photos": [{"path": "Pictures/0.jpg", "filename": "0.jpg"}]}),
             ],
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)

            _press(win, Qt.Key.Key_Down)  # index 0 = "All photos", index 1 = "beach" (only real suggestion)
            _press(win, Qt.Key.Key_Return)
            assert win.filter_panel.isVisible() is False

            assert _wait_until(lambda: win.active_filter is not None, qapp)
            assert [s.label for s in win.active_filter] == ["beach"]
            assert win.current_entry.path == entries[0].path
            assert "Filtered: beach" in win.filter_badge.text()
            assert win.timer.isActive() is True  # picker closed, auto-advance resumes

            _press(win, Qt.Key.Key_Right)  # only one matching photo - stays on it
            assert win.current_entry.path == entries[0].path
        finally:
            win.close()


def test_space_checks_multiple_entries_applied_as_union(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    payload = {"scene": [{"label": "art", "count": 1}, {"label": "zoo", "count": 1}], "object": [], "face": []}
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=_sequenced_classify_side_effect(
                 payload,
                 {"photos": [{"path": "Pictures/0.jpg", "filename": "0.jpg"}]},  # art
                 {"photos": [{"path": "Pictures/1.jpg", "filename": "1.jpg"}]},  # zoo
             ),
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "art" in win.filter_content.text(), qapp)
            # options (alphabetical): [All photos, art, zoo]
            _press(win, Qt.Key.Key_Down)  # -> art
            _press(win, Qt.Key.Key_Space)  # check art
            _press(win, Qt.Key.Key_Down)  # -> zoo
            _press(win, Qt.Key.Key_Space)  # check zoo
            assert "☑" in win.filter_content.text()
            _press(win, Qt.Key.Key_Return)  # apply both checked entries

            assert _wait_until(lambda: win.active_filter is not None, qapp)
            assert {s.label for s in win.active_filter} == {"art", "zoo"}
            assert win._active_filter_count == 2  # union: Pictures/0.jpg (art) + Pictures/1.jpg (zoo)
        finally:
            win.close()


def test_space_on_all_photos_clears_pending_selections(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    payload = {"scene": [{"label": "art", "count": 1}], "object": [], "face": []}
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.classify.requests.get", return_value=_fake_classify_response(payload)):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "art" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)  # -> art
            _press(win, Qt.Key.Key_Space)  # check it
            assert win._filter_selected

            _press(win, Qt.Key.Key_Up)  # -> All photos
            _press(win, Qt.Key.Key_Space)  # clears every checked entry
            assert win._filter_selected == set()
        finally:
            win.close()


def test_enter_on_all_photos_clears_active_filter(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=[
                 _fake_classify_response(CATEGORIES_PAYLOAD),
                 _fake_classify_response({"photos": [{"path": "Pictures/0.jpg", "filename": "0.jpg"}]}),
             ],
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)
            _press(win, Qt.Key.Key_Return)
            assert _wait_until(lambda: win.active_filter is not None, qapp)

            _press(win, Qt.Key.Key_F)  # reopens with the cursor on the active "beach" entry
            _press(win, Qt.Key.Key_Up)  # move to "All photos" (index 0)
            _press(win, Qt.Key.Key_Return)
            assert win.active_filter is None
            assert win.filter_badge.isVisible() is False
        finally:
            win.close()


def test_second_f_press_cancels_without_change(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.classify.requests.get", return_value=_fake_classify_response(CATEGORIES_PAYLOAD)):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)

            _press(win, Qt.Key.Key_F)
            assert win.filter_panel.isVisible() is False
            assert win.active_filter is None
        finally:
            win.close()


def _sequenced_classify_side_effect(*steps):
    """Each step is either a response payload (dict) or a (payload, delay)
    tuple; returns a `requests.get`-compatible side_effect function that
    serves them in order, sleeping first for any step with a delay."""
    calls = iter(steps)

    def _side_effect(*args, **kwargs):
        step = next(calls)
        if isinstance(step, tuple):
            payload, delay = step
            time.sleep(delay)
        else:
            payload = step
        return _fake_classify_response(payload)

    return _side_effect


def test_loading_status_persists_past_three_seconds_for_slow_filter_fetch(qapp, tmp_path):
    """A popular category can take well over 3s to paginate (observed: ~28s
    for 55k matches against the real service) - the "Loading…" badge must
    stay up until the fetch actually resolves, not vanish on a fixed timer
    while the fetch is still running in the background."""
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=_sequenced_classify_side_effect(
                 CATEGORIES_PAYLOAD,
                 ({"photos": [{"path": "Pictures/0.jpg", "filename": "0.jpg"}]}, 3.5),
             ),
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)
            _press(win, Qt.Key.Key_Return)

            assert "Loading" in win.filter_badge.text()
            time.sleep(3.2)  # past the old 3s auto-hide timer, before the 3.5s-delayed fetch resolves
            qapp.processEvents()
            assert win.filter_badge.isVisible() is True
            assert "Loading" in win.filter_badge.text(), "badge must not vanish while the fetch is still in flight"

            assert _wait_until(lambda: win.active_filter is not None, qapp, timeout=5.0)
            assert "Filtered: beach" in win.filter_badge.text()
        finally:
            win.close()


def test_clearing_while_filter_still_loading_resets_badge(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=_sequenced_classify_side_effect(
                 CATEGORIES_PAYLOAD,
                 ({"photos": [{"path": "Pictures/0.jpg", "filename": "0.jpg"}]}, 2.0),
             ),
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)
            _press(win, Qt.Key.Key_Return)
            assert "Loading" in win.filter_badge.text()

            win.apply_filter([])  # e.g. user reopens the picker and clears while it's still loading
            assert win.filter_badge.isVisible() is False

            time.sleep(2.5)
            qapp.processEvents()
            assert win.filter_badge.isVisible() is False, "the now-stale fetch must not resurrect the badge"
            assert win.active_filter is None
        finally:
            win.close()


def test_zero_matches_flashes_message_and_leaves_state(qapp, tmp_path):
    entries = _entries_under_pictures(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch(
             "photo_slideshow.classify.requests.get",
             side_effect=[
                 _fake_classify_response(CATEGORIES_PAYLOAD),
                 _fake_classify_response({"photos": []}),
             ],
         ):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
            photo_root=tmp_path,
        )
        try:
            _press(win, Qt.Key.Key_F)
            assert _wait_until(lambda: "beach" in win.filter_content.text(), qapp)
            _press(win, Qt.Key.Key_Down)
            _press(win, Qt.Key.Key_Return)

            assert _wait_until(lambda: "No photos found" in win.filter_badge.text(), qapp)
            assert win.active_filter is None
        finally:
            win.close()


# -- location filter -----------------------------------------------------

def _entries_with_locations(tmp_path, coords) -> list[PhotoEntry]:
    pictures = tmp_path / "Pictures"
    pictures.mkdir(exist_ok=True)
    entries = []
    for i, (lat, lon) in enumerate(coords):
        p = pictures / f"{i}.jpg"
        Image.new("RGB", (64, 64), color=(100 + i, 100, 100)).save(p)
        entries.append(PhotoEntry(path=str(p), mtime=0, size=0, taken_ts=1000.0 + i, lat=lat, lon=lon))
    return entries


def test_location_suggested_from_cache_and_filters_playlist_without_inference_host(qapp, tmp_path):
    """Locations work with no --inference-host at all - the `window`-style
    setup here deliberately omits inference_host to prove the filter isn't
    gated on the classify service."""
    from photo_slideshow.geocode import cache_key

    paris = (48.8584, 2.2945)
    elsewhere = (10.0, 10.0)
    entries = _entries_with_locations(tmp_path, [paris, paris, elsewhere])
    geocode_cache_path = tmp_path / "geocode-cache.json"
    geocode_cache_path.write_text(json.dumps({cache_key(*paris): "Paris, France"}))

    win = SlideshowWindow(
        entries=entries, interval_ms=100_000, fade_ms=0,
        geocode_cache_path=geocode_cache_path,
        user_agent="test-agent/1.0",
        remote_control_enabled=False,
    )
    try:
        assert win.classify is None
        assert win.has_locations is True

        _press(win, Qt.Key.Key_F)
        assert win.filter_panel.isVisible() is True
        text = win.filter_content.text()
        assert "Paris, France" in text
        assert "(2)" in text  # matches only the 2 entries at the cached coordinates, not the 3rd elsewhere

        _press(win, Qt.Key.Key_Down)
        _press(win, Qt.Key.Key_Return)

        assert win.active_filter is not None
        assert [s.kind for s in win.active_filter] == ["location"]
        assert [s.label for s in win.active_filter] == ["Paris, France"]
        assert win._active_filter_count == 2
        assert win.current_entry.path in (entries[0].path, entries[1].path)
    finally:
        win.close()


def test_n_key_filters_to_recently_taken_photos(window):
    """window's fixture entries have taken_ts 1000..1004 (see _entries) -
    with the default recent_count=200 (far more than the 5 available),
    "recent" should match everything, but still go through the same
    active_filter/badge machinery as any other filter."""
    _press(window, Qt.Key.Key_N)
    assert window.active_filter is not None
    assert [s.kind for s in window.active_filter] == ["recent"]
    assert window._active_filter_count == 5


def test_n_key_respects_recent_count(qapp, tmp_path):
    entries = _entries(5)  # taken_ts 1000..1004 - 1004 is the most recent
    win = SlideshowWindow(
        entries=entries, interval_ms=100_000, fade_ms=0,
        geocode_cache_path=tmp_path / "geocode-cache.json",
        user_agent="test-agent/1.0",
        remote_control_enabled=False,
        recent_count=2,
    )
    try:
        _press(win, Qt.Key.Key_N)
        assert win._active_filter_count == 2
        assert win.current_entry.path in (entries[3].path, entries[4].path)  # the 2 most recently taken
    finally:
        win.close()


def test_n_key_again_clears_the_recent_filter(window):
    _press(window, Qt.Key.Key_N)
    assert window.active_filter is not None

    _press(window, Qt.Key.Key_N)
    assert window.active_filter is None
    assert window.filter_badge.isVisible() is False


def test_no_gps_data_and_no_inference_host_flashes_not_configured(window):
    """The `window` fixture has neither GPS-tagged entries nor inference_host."""
    assert window.classify is None
    assert window.has_locations is False
    _press(window, Qt.Key.Key_F)
    assert window.filter_panel.isVisible() is False
    assert "not configured" in window.filter_badge.text()


def test_find_suggestion_matches_display_not_bare_label():
    """Regression test: the remote control's word datalist is populated
    from .display (e.g. "Steve (face)"), so matching must be against
    .display too - matching against .label alone would silently miss every
    face suggestion selected from the mobile page."""
    win = SlideshowWindow.__new__(SlideshowWindow)  # bypass __init__: only exercising a pure lookup method
    win._filter_suggestions = [Suggestion(label="Steve", kind="face", count=5)]
    win._place_suggestions = []
    assert win._find_suggestion("Steve (face)") is win._filter_suggestions[0]
    assert win._find_suggestion("Steve") is None


def test_location_suggestions_grow_as_photos_are_captioned(qapp, tmp_path):
    """No pre-existing geocode cache - the location filter list starts
    empty and gains an entry once the normal caption flow resolves it,
    with no filter picker ever having been opened."""
    entries = _entries_with_locations(tmp_path, [(48.8584, 2.2945)])
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response("Paris", "France")):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            assert win._filter_suggestions == []  # nothing cached yet at construction time
            assert _wait_until(lambda: any(s.label == "Paris, France" for s in win._filter_suggestions), qapp)
        finally:
            win.close()


# -- QR download overlay --------------------------------------------------

def _entries_with_real_files(tmp_path, n=3) -> list[PhotoEntry]:
    entries = []
    for i in range(n):
        p = tmp_path / f"photo{i}.jpg"
        Image.new("RGB", (64, 64), color=(100 + i, 100, 100)).save(p)
        entries.append(PhotoEntry(path=str(p), mtime=0, size=0, taken_ts=1000.0 + i, lat=None, lon=None))
    return entries


def test_i_key_shows_working_download_qr_code(qapp, tmp_path):
    import base64
    import urllib.request

    entries = _entries_with_real_files(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=True, download_port=0, download_ttl=60,
            remote_control_enabled=False,
        )
        try:
            _press(win, Qt.Key.Key_I)
            assert win.qr_label.pixmap() is not None and not win.qr_label.pixmap().isNull()

            # issue a fresh token the same way _update_download_qr did, and
            # fetch it for real to confirm the server actually serves the
            # photo - embedded in the landing page's HTML, not as a raw
            # attachment (see download_server.py for why: iOS Safari's
            # forced-download flow doesn't reliably save images to Photos)
            token = win.download_server.issue_token(win.current_entry.path, 60)
            resp = urllib.request.urlopen(f"http://127.0.0.1:{win.download_server.port}/d/{token}", timeout=5)
            html = resp.read().decode("utf-8")
            marker = "base64,"
            start = html.index(marker) + len(marker)
            end = html.index('"', start)
            assert base64.b64decode(html[start:end]) == Path(win.current_entry.path).read_bytes()
        finally:
            win.close()


def test_navigating_with_exif_open_issues_fresh_token_per_photo(qapp, tmp_path):
    entries = _entries_with_real_files(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=True, download_port=0, download_ttl=60,
            remote_control_enabled=False,
        )
        try:
            _press(win, Qt.Key.Key_I)
            first_qr = win.qr_label.pixmap().toImage()
            _press(win, Qt.Key.Key_Right)
            second_qr = win.qr_label.pixmap().toImage()
            assert first_qr != second_qr, "QR code should change for a different photo"
        finally:
            win.close()


def test_no_download_server_hides_qr_section(window):
    """The `window` fixture uses download_enabled=False."""
    _press(window, Qt.Key.Key_I)
    assert window.qr_label.pixmap() is None or window.qr_label.pixmap().isNull()


# -- Chromecast -------------------------------------------------------------

def _entries_with_real_images(tmp_path, n=3) -> list[PhotoEntry]:
    entries = []
    for i in range(n):
        p = tmp_path / f"photo{i}.jpg"
        Image.new("RGB", (320, 240), color=(i * 10, 0, 0)).save(p)
        entries.append(PhotoEntry(path=str(p), mtime=0, size=0, taken_ts=1000.0 + i, lat=None, lon=None))
    return entries


def test_c_key_toggles_cast_session(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=False,
        )
        try:
            assert win.cast_session is mock_session
            _press(win, Qt.Key.Key_C)
            assert win.casting is True
            mock_session.start.assert_called_once_with("Living Room TV")
            mock_session.push.assert_called_once()  # priming push for the currently-shown photo

            _press(win, Qt.Key.Key_C)
            assert win.casting is False
            mock_session.stop.assert_called_once()
        finally:
            win.close()


def test_navigating_while_casting_pushes_each_photo(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=False,
        )
        try:
            _press(win, Qt.Key.Key_C)  # start casting: 1 priming push
            mock_session.push.reset_mock()

            _press(win, Qt.Key.Key_Right)
            _press(win, Qt.Key.Key_Right)
            assert mock_session.push.call_count == 2
            for call in mock_session.push.call_args_list:
                assert isinstance(call.args[0], (bytes, bytearray))
        finally:
            win.close()


def test_cast_push_falls_back_to_placeholder_when_render_totally_fails(qapp, tmp_path):
    """Remote-library mode: entry.path is an opaque relative id with no
    local file behind it - if the resize client also fails, _push_to_cast
    must not crash, and should still push valid (placeholder) JPEG bytes."""
    entries = [
        PhotoEntry(path="Pictures/nope.jpg", mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None),
    ]
    mock_session = MagicMock()

    class _FailingResizeClient:
        def render(self, entry, caption, rotation, correct_exif=True):
            raise ConnectionError("fedora is down")

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=False,
        )
        try:
            win.resize_client = _FailingResizeClient()
            _press(win, Qt.Key.Key_C)  # must not crash despite the render failure
            assert mock_session.push.call_count == 1
            pushed_bytes = mock_session.push.call_args.args[0]
            assert isinstance(pushed_bytes, (bytes, bytearray))
            Image.open(io.BytesIO(pushed_bytes))  # valid JPEG, doesn't raise
        finally:
            win.close()


def test_no_chromecast_name_means_no_session(window):
    """The `window` fixture doesn't pass chromecast_name."""
    assert window.cast_session is None
    _press(window, Qt.Key.Key_C)  # must not crash
    assert window.casting is False


# -- remote control ---------------------------------------------------------

def test_remote_command_dispatch_calls_matching_methods(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            targets = ["next_photo", "previous_photo", "toggle_pause", "rotate_current", "toggle_cast", "close"]
            for action, method_name in zip(["next", "prev", "pause", "rotate", "cast", "quit"], targets):
                with patch.object(win, method_name) as mock_method:
                    win._on_remote_command(action)
                    mock_method.assert_called_once()
        finally:
            win.close()


def test_qr_shown_only_while_casting(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=True, remote_control_port=0,
        )
        try:
            assert win.remote_qr_label.isVisible() is False

            _press(win, Qt.Key.Key_C)  # start casting
            assert win.remote_qr_label.isVisible() is True
            assert not win.remote_qr_label.pixmap().isNull()

            _press(win, Qt.Key.Key_C)  # stop casting
            assert win.remote_qr_label.isVisible() is False
        finally:
            win.close()


def test_w_key_toggles_web_viewer_qr(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            web_viewer_port=8423,
        )
        try:
            assert win.web_qr_label.isVisible() is False

            _press(win, Qt.Key.Key_W)
            assert win.web_qr_label.isVisible() is True
            assert not win.web_qr_label.pixmap().isNull()

            _press(win, Qt.Key.Key_W)
            assert win.web_qr_label.isVisible() is False
        finally:
            win.close()


def test_remote_qr_repositions_once_cast_badge_appears(qapp, tmp_path):
    """Regression test for the reported overlap: toggle_cast() shows the QR
    synchronously, but the cast badge only appears moments later when
    CastSession's background thread emits its first status update
    ("Connecting to ..."). The QR must reposition once that arrives instead
    of assuming the badge stayed hidden - otherwise the newly-appeared
    badge is drawn right on top of it."""
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=True, remote_control_port=0,
        )
        try:
            _press(win, Qt.Key.Key_C)  # start casting; the mock never emits status_changed on its own
            assert win.cast_badge.isVisible() is False
            qr_top_before_badge = win.remote_qr_label.y()

            win._on_cast_status("Connecting to Living Room TV…")  # simulates the background thread's first status
            assert win.cast_badge.isVisible() is True
            qr_top_after_badge = win.remote_qr_label.y()

            assert qr_top_after_badge > qr_top_before_badge, "QR should move down once the badge above it appears"
            assert qr_top_after_badge == 24 + win.cast_badge.height() + 8
            assert not win.cast_badge.geometry().intersects(win.remote_qr_label.geometry())
        finally:
            win.close()


def test_remote_control_state_tracks_pause_and_cast(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=True, remote_control_port=0,
        )
        try:
            assert win.remote_control.get_state() == {
                "paused": False, "casting": False, "cast_available": True,
                "active_filter": None, "active_filter_count": None,
            }

            _press(win, Qt.Key.Key_Space)
            assert win.remote_control.get_state()["paused"] is True
            _press(win, Qt.Key.Key_Space)
            assert win.remote_control.get_state()["paused"] is False

            _press(win, Qt.Key.Key_C)
            assert win.remote_control.get_state()["casting"] is True
            _press(win, Qt.Key.Key_C)
            assert win.remote_control.get_state()["casting"] is False
        finally:
            win.close()


def test_no_remote_control_does_not_crash(window):
    """The `window` fixture uses remote_control_enabled=False."""
    assert window.remote_control is None


# -- fade state machine --------------------------------------------------

def test_rapid_next_photo_during_fade_does_not_crash(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(10), interval_ms=100_000, fade_ms=200,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            for _ in range(10):
                win.next_photo()  # fires while the previous fade is still mid-animation
            assert win._fade_phase in ("out", "in")
            assert win.current_entry is not None
        finally:
            win.close()


# -- active hours ---------------------------------------------------------

def test_active_hours_blanks_and_composes_with_pause(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            active_hours=(dt_time(9, 0), dt_time(17, 0)),
            remote_control_enabled=False,
        )
        try:
            with patch.object(app_mod, "datetime") as mock_dt:
                mock_dt.now.return_value.time.return_value = dt_time(2, 0)  # outside 9-17
                win._check_active_hours()
            assert win.blanked is True
            assert win.blank_overlay.isVisible() is True
            assert win.timer.isActive() is False

            win.toggle_pause()  # pause while already blanked

            with patch.object(app_mod, "datetime") as mock_dt:
                mock_dt.now.return_value.time.return_value = dt_time(12, 0)  # back inside 9-17
                win._check_active_hours()
            assert win.blanked is False
            assert win.blank_overlay.isVisible() is False
            assert win.timer.isActive() is False, "still manually paused, should not auto-resume"

            win.toggle_pause()  # unpause
            assert win.timer.isActive() is True
        finally:
            win.close()


def test_no_active_hours_never_blanks(window):
    window._check_active_hours()
    assert window.blanked is False
    assert window.timer.isActive() is True


# -- date marker ------------------------------------------------------------

def test_caption_marks_guessed_dates():
    guessed = PhotoEntry(path="/x.jpg", mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None, date_is_guess=True)
    real = PhotoEntry(path="/y.jpg", mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None, date_is_guess=False)

    assert app_mod._format_date(guessed).endswith("*")
    assert not app_mod._format_date(real).endswith("*")
    assert app_mod._format_date(guessed).rstrip("*") == app_mod._format_date(real)


# -- rotation ---------------------------------------------------------------

def test_r_key_rotates_and_persists_per_photo(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            entry = win.current_entry
            unrotated = win.image_label.pixmap()
            assert unrotated.width() > unrotated.height(), "fixture image is landscape"

            _press(win, Qt.Key.Key_R)
            assert win.rotation_by_path[entry.path] == 90
            rotated = win.image_label.pixmap()
            assert rotated.height() > rotated.width(), "90 deg rotation should flip landscape to portrait"

            _press(win, Qt.Key.Key_R)
            _press(win, Qt.Key.Key_R)
            _press(win, Qt.Key.Key_R)
            assert win.rotation_by_path[entry.path] == 0, "four 90 deg turns should return to the start"

            # rotation persists per-photo even after navigating away and back
            _press(win, Qt.Key.Key_R)
            win._advance(entries[1], animate=False)
            win._advance(entry, animate=False)
            assert win.rotation_by_path[entry.path] == 90
        finally:
            win.close()


def test_r_key_repushes_rotated_image_while_casting(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path)
    mock_session = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch.object(app_mod, "CastSession", return_value=mock_session):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            chromecast_name="Living Room TV", chromecast_port=0,
            remote_control_enabled=False,
        )
        try:
            _press(win, Qt.Key.Key_C)  # start casting: 1 priming push
            mock_session.push.assert_called_once()

            _press(win, Qt.Key.Key_R)
            assert mock_session.push.call_count == 2, "rotating while casting should re-push the current photo"
        finally:
            win.close()


def test_r_key_without_casting_does_not_push(window):
    """The `window` fixture doesn't configure a Chromecast."""
    _press(window, Qt.Key.Key_R)  # must not crash with cast_session is None
    assert window.rotation_by_path[window.current_entry.path] == 90


# -- shared prefs service (prefs_client) --------------------------------------

def test_r_key_patches_prefs_client_instead_of_writing_local_file(window, tmp_path):
    window.prefs_client = MagicMock()
    window.prefs_path = tmp_path / "photo-prefs.json"  # would be used if prefs_client were absent
    entry = window.current_entry

    _press(window, Qt.Key.Key_R)

    window.prefs_client.patch.assert_called_once_with(entry.path, rotation_degrees=90)
    assert not window.prefs_path.exists(), "prefs_client configured - the local file must not be touched"


def test_x_key_patches_prefs_client_with_hidden_and_clears_rotation_oriented(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry

    _press(window, Qt.Key.Key_X)

    window.prefs_client.patch.assert_called_once_with(
        entry.path, hidden=True, rotation_degrees=None, oriented=False
    )


def test_orientation_resolved_patches_prefs_client_with_applied_rotation(window):
    window.prefs_client = MagicMock()
    entry = _entries(1)[0]
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.9))

    window.prefs_client.patch.assert_called_once_with(entry.path, oriented=True, rotation_degrees=90)


def test_orientation_resolved_patches_prefs_client_with_just_oriented_when_not_applied(window):
    window.prefs_client = MagicMock()
    entry = _entries(1)[0]
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.1))

    window.prefs_client.patch.assert_called_once_with(entry.path, oriented=True)


# -- location/description ('e') ---------------------------------------------

def test_caption_prefers_entered_location_and_shows_description(qapp, tmp_path):
    entries = _entries_with_locations(tmp_path, [(48.8584, 2.2945)])
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response("Paris", "France")):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            location_by_path={entries[0].path: "Eiffel Tower"},
            description_by_path={entries[0].path: "Honeymoon"},
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            text = win.caption_label.text()
            assert text.startswith("Eiffel Tower  ·  ")
            assert text.endswith("\nHoneymoon")
            assert "Paris" not in text
            assert [s.label for s in win._filter_suggestions if s.kind == "location"] == ["Eiffel Tower"]
        finally:
            win.close()


def test_e_key_saves_location_and_description_to_prefs_client(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry

    with patch.object(window, "_ask_details", return_value=("  Leeds ", "Tom's birthday", None)):
        _press(window, Qt.Key.Key_E)

    window.prefs_client.patch.assert_called_once_with(entry.path, location="Leeds", description="Tom's birthday")
    assert window.location_by_path[entry.path] == "Leeds"
    assert window.caption_label.text().startswith("Leeds")
    assert window.caption_label.text().endswith("\nTom's birthday")
    assert any(s.label == "Leeds" and s.kind == "location" for s in window._filter_suggestions)


def test_e_key_blanking_a_field_clears_it_and_leaves_unchanged_fields_alone(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry
    window.location_by_path[entry.path] = "Leeds"
    window.description_by_path[entry.path] = "Tom's birthday"

    with patch.object(window, "_ask_details", return_value=("", "Tom's birthday", None)):
        _press(window, Qt.Key.Key_E)

    window.prefs_client.patch.assert_called_once_with(entry.path, location=None)
    assert entry.path not in window.location_by_path


def test_e_key_cancel_saves_nothing(window):
    window.prefs_client = MagicMock()
    with patch.object(window, "_ask_details", return_value=None):
        _press(window, Qt.Key.Key_E)
    window.prefs_client.patch.assert_not_called()


def test_e_key_persists_to_local_file_without_prefs_client(window, tmp_path):
    window.prefs_path = tmp_path / "photo-prefs.json"
    entry = window.current_entry

    with patch.object(window, "_ask_details", return_value=("Leeds", "Tom's birthday", None)):
        _press(window, Qt.Key.Key_E)

    prefs = load_prefs(window.prefs_path)
    assert prefs.locations == {entry.path: "Leeds"}
    assert prefs.descriptions == {entry.path: "Tom's birthday"}


def test_e_key_saves_entered_date_and_caption_and_info_show_it(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry
    derived = window.caption_label.text()

    with patch.object(window, "_ask_details", return_value=("", "", "1982-11")):
        _press(window, Qt.Key.Key_E)

    window.prefs_client.patch.assert_called_once_with(entry.path, date="1982-11")
    assert window.date_by_path[entry.path] == "1982-11"
    assert window.caption_label.text() == "November 1982"
    assert derived and derived != "November 1982"

    window.exif_visible = True
    window._update_exif_panel()
    info = window.exif_content.text()
    assert "Taken: 1970-01-01" in info  # the photo's own date is still shown...
    assert "Date entered: November 1982 (1982-11)" in info  # ...alongside the entered one


def test_e_key_clearing_the_date_reverts_to_the_photos_own(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry
    window.date_by_path[entry.path] = "1982-11"
    window.location_by_path[entry.path] = "Leeds"

    with patch.object(window, "_ask_details", return_value=("Leeds", "", None)):
        _press(window, Qt.Key.Key_E)

    window.prefs_client.patch.assert_called_once_with(entry.path, date=None)
    assert entry.path not in window.date_by_path
    assert window.caption_label.text() == f"Leeds  ·  {format_date(entry)}"


def test_e_key_unchanged_date_is_not_resent(window):
    window.prefs_client = MagicMock()
    entry = window.current_entry
    window.date_by_path[entry.path] = "1982-11"

    with patch.object(window, "_ask_details", return_value=("Leeds", "", "1982-11")):
        _press(window, Qt.Key.Key_E)

    window.prefs_client.patch.assert_called_once_with(entry.path, location="Leeds")


def test_details_dialog_refuses_to_save_an_unrecognised_date(window):
    entry = window.current_entry
    window.date_by_path[entry.path] = "2014-05-04"
    seen = {}

    def fake_exec(dialog):
        location, description, date_edit = dialog.findChildren(QLineEdit)
        seen["prefilled"] = date_edit.text()
        hint = dialog.findChild(QLabel, "dateHint")
        save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
        date_edit.setText("31-02-2014")
        save.click()
        seen["rejected_bad_date"] = dialog.result() != QDialog.DialogCode.Accepted
        seen["error_hint"] = hint.text()
        date_edit.setText("nov 82")
        seen["hint"] = hint.text()
        save.click()
        return dialog.result()

    class ScriptedDialog(QDialog):
        def exec(self):
            return fake_exec(self)

    with patch.object(app_mod, "QDialog", ScriptedDialog):
        result = window._ask_details(entry)

    assert seen["prefilled"] == "04-05-2014"  # shown back the European way
    assert seen["rejected_bad_date"]
    assert seen["error_hint"].startswith("Not a date")
    assert seen["hint"] == "→ November 1982"
    assert result == ("", "", "1982-11")


def test_close_stops_prefs_client(qapp, tmp_path):
    mock_prefs_client = MagicMock()
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(1), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            prefs_client=mock_prefs_client,
            download_enabled=False, remote_control_enabled=False,
        )
        win.close()
    mock_prefs_client.stop.assert_called_once()


# -- hiding -------------------------------------------------------------------

def test_x_key_hides_current_photo_and_advances(window):
    hidden = window.current_entry
    _press(window, Qt.Key.Key_X)

    assert window.current_entry is not hidden
    assert hidden.path in window.hidden_paths
    assert hidden not in window.all_entries
    assert all(e.path != hidden.path for e in window.history)

    # never comes back up, however many times we cycle through
    for _ in range(50):
        assert window.current_entry.path != hidden.path
        window.next_photo()


def test_x_key_drops_a_rotation_recorded_for_the_hidden_photo(window):
    entry = window.current_entry
    _press(window, Qt.Key.Key_R)
    assert entry.path in window.rotation_by_path

    _press(window, Qt.Key.Key_X)
    assert entry.path not in window.rotation_by_path


def test_x_key_does_not_skip_forward_history(window):
    """Hiding the photo you're currently looking back at (via Left) should
    reveal whatever was next in the forward/redo history, not skip past it."""
    a = window.current_entry
    window.next_photo()
    b = window.current_entry
    window.next_photo()
    window.previous_photo()
    assert window.current_entry is b

    _press(window, Qt.Key.Key_X)  # hide b - a is still in history behind it

    assert window.current_entry is not b
    assert b.path not in [e.path for e in window.history]


def test_x_key_hiding_every_photo_shows_a_message_without_crashing(qapp, tmp_path):
    entries = _entries(1)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            _press(win, Qt.Key.Key_X)
            assert win.all_entries == []
            assert win.current_entry is None
            assert win.timer.isActive() is False
            assert "no photos left" in win.image_label.text().lower()
        finally:
            win.close()


def test_x_key_persists_hidden_photo_to_disk(qapp, tmp_path):
    entries = _entries(3)
    prefs_path = tmp_path / "photo-prefs.json"
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            prefs_path=prefs_path,
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            hidden = win.current_entry
            _press(win, Qt.Key.Key_X)
        finally:
            win.close()

    hidden_paths = load_prefs(prefs_path).hidden
    assert hidden_paths == {hidden.path}


def test_previously_hidden_photos_are_reloaded_as_hidden(qapp, tmp_path):
    """A photo hidden in an earlier run (as main.py would load it via
    load_prefs) must start out hidden - excluded from `entries` like
    main.py does, with the full hidden set carried forward so later hides
    in this run get persisted alongside it, not overwriting it."""
    entries = _entries(3)
    prefs_path = tmp_path / "photo-prefs.json"
    previously_hidden = entries[1].path
    live_entries = [e for e in entries if e.path != previously_hidden]

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=live_entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            prefs_path=prefs_path,
            hidden_paths={previously_hidden},
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            assert all(e.path != previously_hidden for e in win.all_entries)
            _press(win, Qt.Key.Key_X)  # hide a second photo this run
        finally:
            win.close()

    hidden_paths = load_prefs(prefs_path).hidden
    assert previously_hidden in hidden_paths
    assert len(hidden_paths) == 2


def test_x_key_drops_an_orientation_check_recorded_for_the_hidden_photo(window):
    entry = window.current_entry
    window.oriented_paths.add(entry.path)

    _press(window, Qt.Key.Key_X)

    assert entry.path not in window.oriented_paths


# -- automatic orientation guessing -------------------------------------------

def test_orientation_service_created_only_with_inference_host(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(1), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            assert win.orientation is None
        finally:
            win.close()

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(1), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False, remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            assert win.orientation is not None
        finally:
            win.close()


def test_show_entry_requests_a_guess_when_orientation_configured(qapp, tmp_path):
    entries = _entries(1)
    entries[0].exif_orientation = 1
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False, remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            win.orientation = MagicMock()
            win._show_entry(entries[0])
            win.orientation.request.assert_called_once_with(entries[0])
        finally:
            win.close()


def test_maybe_guess_orientation_requests_for_photo_with_no_exif_orientation(window):
    window.orientation = MagicMock()
    entry = _entries(1)[0]
    entry.exif_orientation = 1

    window._maybe_guess_orientation(entry)

    window.orientation.request.assert_called_once_with(entry)


def test_maybe_guess_orientation_skips_photo_with_known_exif_orientation(window):
    window.orientation = MagicMock()
    entry = _entries(1)[0]
    entry.exif_orientation = 6  # EXIF already says how to display it - never second-guessed

    window._maybe_guess_orientation(entry)

    window.orientation.request.assert_not_called()


def test_maybe_guess_orientation_skips_videos(window):
    window.orientation = MagicMock()
    entry = _video_entry()
    entry.exif_orientation = 1

    window._maybe_guess_orientation(entry)

    window.orientation.request.assert_not_called()


def test_maybe_guess_orientation_skips_already_checked_photo(window):
    window.orientation = MagicMock()
    entry = _entries(1)[0]
    entry.exif_orientation = 1
    window.oriented_paths.add(entry.path)

    window._maybe_guess_orientation(entry)

    window.orientation.request.assert_not_called()


def test_maybe_guess_orientation_skips_manually_rotated_photo(window):
    """A photo the user (or an earlier guess) already set a rotation for
    is never re-asked - avoids a stale in-flight request later clobbering
    it, see test_orientation_resolved_never_overwrites_a_newer_rotation."""
    window.orientation = MagicMock()
    entry = _entries(1)[0]
    entry.exif_orientation = 1
    window.rotation_by_path[entry.path] = 90

    window._maybe_guess_orientation(entry)

    window.orientation.request.assert_not_called()


def test_orientation_resolved_applies_a_confident_guess(window):
    entry = _entries(1)[0]  # exif_orientation defaults to 1 - eligible for auto-apply
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.9))

    assert window.rotation_by_path[entry.path] == 90
    assert entry.path in window.oriented_paths


def test_orientation_resolved_discards_a_low_confidence_guess(window):
    entry = _entries(1)[0]
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.1))

    assert entry.path not in window.rotation_by_path
    assert entry.path in window.oriented_paths  # checked regardless - never re-asked


def test_orientation_resolved_discards_a_zero_degree_guess(window):
    """rotation_degrees == 0 means 'already upright' - nothing to apply,
    and no reason to litter rotation_by_path with a no-op entry."""
    entry = _entries(1)[0]
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=0, confidence=0.99))

    assert entry.path not in window.rotation_by_path
    assert entry.path in window.oriented_paths


def test_orientation_resolved_never_overwrites_a_newer_rotation(window):
    """A manual 'r' press (or an earlier guess) that landed while this
    request was in flight must win - the guess is discarded, not stomped
    over it."""
    entry = _entries(1)[0]
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry
    window.rotation_by_path[entry.path] = 270

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.99))

    assert window.rotation_by_path[entry.path] == 270
    assert entry.path in window.oriented_paths


def test_orientation_resolved_never_auto_applies_for_a_known_exif_orientation(window):
    """The 'i' overlay's diagnostic lookup (_orientation_lines) asks about
    photos with perfectly good EXIF orientation too, purely so the guess
    can be judged by eye against a known-correct answer - such a guess
    must never be silently applied, unlike a real
    _maybe_guess_orientation-triggered request."""
    entry = _entries(1)[0]
    entry.exif_orientation = 6  # EXIF already says how to display this
    window._entry_by_path[entry.path] = entry
    window.current_entry = entry

    window._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=90, confidence=0.99))

    assert entry.path not in window.rotation_by_path
    assert entry.path not in window.oriented_paths


def test_orientation_resolved_reapplies_pixmap_only_for_current_entry(window):
    entries = _entries(2)
    for e in entries:
        window._entry_by_path[e.path] = e
    window.current_entry = entries[0]
    with patch.object(window, "_apply_pixmap") as mock_apply:
        window._on_orientation_resolved(entries[1].path, OrientationResult(rotation_degrees=90, confidence=0.9))
        mock_apply.assert_not_called()

        window._on_orientation_resolved(entries[0].path, OrientationResult(rotation_degrees=90, confidence=0.9))
        mock_apply.assert_called_once()


def test_orientation_guess_persists_to_disk(qapp, tmp_path):
    entries = _entries(1)
    prefs_path = tmp_path / "photo-prefs.json"
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            prefs_path=prefs_path,
            download_enabled=False, remote_control_enabled=False,
        )
        try:
            entry = win.current_entry
            win._on_orientation_resolved(entry.path, OrientationResult(rotation_degrees=180, confidence=0.95))
        finally:
            win.close()

    prefs = load_prefs(prefs_path)
    rotations, oriented_paths = prefs.rotations, prefs.oriented
    assert rotations[entry.path] == 180
    assert entry.path in oriented_paths


# -- 'i' overlay orientation-guess line ---------------------------------------

def test_orientation_lines_shows_loading_before_resolved(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = None
    entry = _entries(1)[0]

    assert window._orientation_lines(entry) == ["Orientation guess: looking up…"]


def test_orientation_lines_reports_service_error(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(error="connection refused")
    entry = _entries(1)[0]

    lines = window._orientation_lines(entry)
    assert "unavailable" in lines[0]
    assert "connection refused" in lines[0]


def test_orientation_lines_marks_applied_when_confident_and_exif_unknown(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(rotation_degrees=90, confidence=0.9)
    entry = _entries(1)[0]  # exif_orientation defaults to 1 - "no EXIF info"

    lines = window._orientation_lines(entry)
    assert "90" in lines[0] and "90%" in lines[0]
    assert "(applied)" in lines[0]


def test_orientation_lines_marks_not_applied_when_below_threshold(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(rotation_degrees=90, confidence=0.1)
    entry = _entries(1)[0]

    lines = window._orientation_lines(entry)
    assert "not applied" in lines[0]


def test_orientation_lines_marks_comparison_only_when_exif_already_known(window):
    """The whole point of showing this for every photo is to compare the
    guess against photos whose real orientation is already known - such a
    guess is purely informational, never applied, regardless of
    confidence (see test_orientation_resolved_never_auto_applies_for_a_
    known_exif_orientation for the corresponding apply-side guarantee)."""
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(rotation_degrees=90, confidence=0.99)
    entry = _entries(1)[0]
    entry.exif_orientation = 6

    lines = window._orientation_lines(entry)
    assert "comparison only" in lines[0]


def test_orientation_lines_marks_already_upright(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(rotation_degrees=0, confidence=0.95)
    entry = _entries(1)[0]

    lines = window._orientation_lines(entry)
    assert "already upright" in lines[0]


def test_i_overlay_includes_orientation_line_when_configured(window):
    window.orientation = MagicMock()
    window.orientation.lookup.return_value = OrientationResult(rotation_degrees=90, confidence=0.9)

    window._update_exif_panel()

    assert "Orientation guess:" in window.exif_content.text()


def test_i_overlay_omits_orientation_line_without_inference_host(window):
    """The `window` fixture doesn't configure inference_host, so
    window.orientation is None."""
    window._update_exif_panel()

    assert "Orientation guess:" not in window.exif_content.text()


def test_i_overlay_omits_orientation_line_for_videos(window):
    window.orientation = MagicMock()
    window.current_entry = _video_entry()

    window._update_exif_panel()

    window.orientation.lookup.assert_not_called()
    assert "Orientation guess:" not in window.exif_content.text()


def test_i_key_shows_orientation_guess_once_resolved(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path, n=1)
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"rotation_degrees": 90, "confidence": 0.82}
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.orientation.requests.post", return_value=resp):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            _press(win, Qt.Key.Key_I)
            assert "looking up" in win.exif_content.text()

            assert _wait_until(lambda: "Orientation guess: 90" in win.exif_content.text(), qapp)
            assert "82%" in win.exif_content.text()
            assert "(applied)" in win.exif_content.text()
        finally:
            win.close()


# -- busy indicator ------------------------------------------------------------

def test_any_service_busy_false_by_default(window):
    """The `window` fixture has no inference_host, so inference/orientation/
    classify are all None, and the real geocoder has nothing pending."""
    assert window._any_service_busy() is False


def test_any_service_busy_true_when_geocoder_busy(window):
    window.geocoder = MagicMock()
    window.geocoder.is_busy.return_value = True

    assert window._any_service_busy() is True


def test_any_service_busy_true_when_inference_busy(window):
    window.inference = MagicMock()
    window.inference.is_busy.return_value = True

    assert window._any_service_busy() is True


def test_any_service_busy_true_when_orientation_busy(window):
    window.orientation = MagicMock()
    window.orientation.is_busy.return_value = True

    assert window._any_service_busy() is True


def test_any_service_busy_true_when_classify_busy(window):
    window.classify = MagicMock()
    window.classify.is_busy.return_value = True

    assert window._any_service_busy() is True


def test_any_service_busy_false_when_all_idle(window):
    window.geocoder = MagicMock()
    window.geocoder.is_busy.return_value = False
    window.inference = MagicMock()
    window.inference.is_busy.return_value = False
    window.orientation = MagicMock()
    window.orientation.is_busy.return_value = False
    window.classify = MagicMock()
    window.classify.is_busy.return_value = False

    assert window._any_service_busy() is False


def test_tick_busy_indicator_shows_and_advances_while_busy(window):
    window.geocoder = MagicMock()
    window.geocoder.is_busy.return_value = True

    window._tick_busy_indicator()

    assert window.busy_indicator.isVisible() is True
    first_frame = window.busy_indicator.text()
    assert first_frame in app_mod.BUSY_SPINNER_FRAMES

    window._tick_busy_indicator()
    assert window.busy_indicator.text() != first_frame  # moved on to the next spinner frame


def test_tick_busy_indicator_hides_once_idle(window):
    window.geocoder = MagicMock()
    window.geocoder.is_busy.return_value = True
    window._tick_busy_indicator()
    assert window.busy_indicator.isVisible() is True

    window.geocoder.is_busy.return_value = False
    window._tick_busy_indicator()

    assert window.busy_indicator.isVisible() is False


def test_pausing_repositions_a_visible_busy_indicator(window):
    """The busy indicator stacks below the pause badge, so toggling pause
    while it's showing must move it, not leave it overlapping the badge
    until the next 90ms tick happens to reposition it."""
    window.geocoder = MagicMock()
    window.geocoder.is_busy.return_value = True
    window._tick_busy_indicator()
    before = window.busy_indicator.pos()

    _press(window, Qt.Key.Key_Space)  # pause - shows the pause badge above it

    assert window.busy_indicator.pos() != before


# -- help overlay -------------------------------------------------------------

def test_h_key_toggles_help_and_pauses_timer(window):
    assert window.help_label.isVisible() is False
    _press(window, Qt.Key.Key_H)
    assert window.help_label.isVisible() is True
    assert window.timer.isActive() is False
    assert "cast current photo" in window.help_label.text()

    _press(window, Qt.Key.Key_H)
    assert window.help_label.isVisible() is False
    assert window.timer.isActive() is True


# -- video metadata in the 'i' overlay --------------------------------------

def test_i_key_shows_video_metadata_for_video_entry(qapp, tmp_path):
    entries = _entries(2)
    entries[0].is_video = True
    entries[0].display_path = entries[0].path  # avoid touching the filesystem

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.app.read_video_metadata_dump", return_value=[("Video #0 codec", "H.264")]) as mock_dump, \
         patch("photo_slideshow.app.read_exif_dump") as mock_exif:
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            win._advance(entries[0], animate=False)
            _press(win, Qt.Key.Key_I)
            text = win.exif_content.text()
            assert "Video metadata:" in text
            assert "Video #0 codec: H.264" in text
            assert "EXIF tags:" not in text
            mock_dump.assert_called_with(entries[0].path)
            mock_exif.assert_not_called()
        finally:
            win.close()


def test_i_key_shows_none_found_when_ffprobe_unavailable(qapp, tmp_path):
    entries = _entries(1)
    entries[0].is_video = True
    entries[0].display_path = entries[0].path

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.app.read_video_metadata_dump", return_value=[]):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            win._advance(entries[0], animate=False)
            _press(win, Qt.Key.Key_I)
            assert "Video metadata:\n  (none found)" in win.exif_content.text()
        finally:
            win.close()


# -- video badge ----------------------------------------------------------

def test_video_badge_shown_only_for_video_entries(qapp, tmp_path):
    entries = _entries(2)
    entries[0].is_video = True
    entries[0].display_path = entries[0].path  # avoid touching the filesystem

    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
        )
        try:
            win._advance(entries[0], animate=False)
            assert win.video_badge.isVisible() is True

            win._advance(entries[1], animate=False)
            assert win.video_badge.isVisible() is False
        finally:
            win.close()


# -- video bursts -----------------------------------------------------------

def _video_entry(path="/photos/clip.mp4", duration=10.0) -> PhotoEntry:
    return PhotoEntry(
        path=path, mtime=0, size=0, taken_ts=1000.0, lat=None, lon=None,
        is_video=True, display_path=path, duration_seconds=duration,
    )


def test_video_burst_eligible_for_normal_video(window):
    assert window._video_burst_eligible(_video_entry()) is True


def test_video_burst_not_eligible_without_duration(window):
    assert window._video_burst_eligible(_video_entry(duration=None)) is False


def test_video_burst_not_eligible_for_photo_entry(window):
    assert window._video_burst_eligible(_entries(1)[0]) is False


def test_video_burst_not_eligible_when_disabled(qapp, tmp_path):
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()):
        win = SlideshowWindow(
            entries=_entries(), interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0", download_enabled=False, remote_control_enabled=False,
            video_burst_seconds=0,
        )
        try:
            assert win._video_burst_eligible(_video_entry()) is False
        finally:
            win.close()


def test_video_burst_fails_closed_while_exclusions_pending(window):
    entry = _video_entry()
    window.classify = MagicMock()
    window.classify.cached_video_exclusions.return_value = None  # still loading
    window._video_exclude_categories = ["beach"]
    window._relative_path_by_path = {entry.path: "clip.mp4"}
    assert window._video_burst_eligible(entry) is False


def test_video_burst_excluded_by_category(window):
    entry = _video_entry()
    window.classify = MagicMock()
    window.classify.cached_video_exclusions.return_value = frozenset({"clip.mp4"})
    window._video_exclude_categories = ["beach"]
    window._relative_path_by_path = {entry.path: "clip.mp4"}
    assert window._video_burst_eligible(entry) is False


def test_video_burst_allowed_when_not_in_exclusions(window):
    entry = _video_entry()
    window.classify = MagicMock()
    window.classify.cached_video_exclusions.return_value = frozenset({"other.mp4"})
    window._video_exclude_categories = ["beach"]
    window._relative_path_by_path = {entry.path: "clip.mp4"}
    assert window._video_burst_eligible(entry) is True


def test_show_entry_defers_burst_start_and_settles_after_the_debounce_window(qapp, window):
    window.video_player = MagicMock()
    entry = _video_entry(duration=10.0)
    window.current_entry = entry

    window._show_entry(entry)

    # Not touched yet - burst start is debounced (see VIDEO_BURST_DEBOUNCE_MS)
    # specifically so rapid navigation never hammers the video player.
    window.video_player.setSource.assert_not_called()
    assert window._bursting is False
    assert window._current_interval_ms == window.interval_ms  # provisional

    assert _wait_until(lambda: window._bursting, qapp, timeout=1.0)
    window.video_player.setSource.assert_called_once()
    window.video_player.play.assert_called_once()
    assert window._current_interval_ms == window.video_burst_ms  # 5s default < 10s duration


def test_rapid_navigation_through_several_videos_never_touches_the_player(qapp, window):
    """The exact scenario that locked up kiwi: holding an arrow key firing
    _show_entry faster than the debounce window must never call
    setSource() for any of the entries skipped past."""
    window.video_player = MagicMock()
    entries = [_video_entry(path=f"/videos/{i}.mp4", duration=10.0) for i in range(5)]

    for entry in entries:
        window.current_entry = entry
        window._show_entry(entry)
        qapp.processEvents()  # let queued events run, but not enough wall-clock time to debounce

    window.video_player.setSource.assert_not_called()

    # Settling on the last one for the full debounce window does start it.
    assert _wait_until(lambda: window._bursting, qapp, timeout=1.0)
    window.video_player.setSource.assert_called_once()


def test_show_entry_uses_full_duration_for_a_short_video(qapp, window):
    window.video_player = MagicMock()
    entry = _video_entry(duration=2.0)  # shorter than the default 5s burst window
    window.current_entry = entry
    window._show_entry(entry)

    assert _wait_until(lambda: window._bursting, qapp, timeout=1.0)
    assert window._current_interval_ms == 2000
    start_arg = window.video_player.setPosition.call_args[0][0]
    assert start_arg == 0  # no slack for a random offset when the clip is shorter than the burst window


def test_show_entry_resets_interval_for_non_video(window):
    window.video_player = MagicMock()
    window._current_interval_ms = 1234
    window._show_entry(_entries(1)[0])
    assert window._current_interval_ms == window.interval_ms


def test_advance_stops_in_progress_burst(window):
    window.video_player = MagicMock()
    window._bursting = True
    window._advance(_entries(1)[0], animate=False)
    window.video_player.stop.assert_called_once()
    assert window._bursting is False


def test_update_timer_state_pauses_and_resumes_burst(window):
    window.video_player = MagicMock()
    window._bursting = True
    window._current_interval_ms = 5000

    window.timer_paused = True
    window._update_timer_state()
    window.video_player.pause.assert_called_once()

    window.timer_paused = False
    window._update_timer_state()
    window.video_player.play.assert_called_once()


# -- face highlighting ('v' key) --------------------------------------------

FACES = [
    {"name": "Steve", "confidence": 0.91, "box": [10, 20, 110, 140]},
    {"name": None, "confidence": 0.6, "box": [200, 30, 260, 100]},
]


def test_rotate_point_identity():
    assert _rotate_point(5, 7, 100, 50, 0) == (5, 7)


def test_rotate_point_90():
    # top-left corner of a 100x50 image moves to the top-right of the
    # rotated 50x100 image under a 90 clockwise turn
    assert _rotate_point(0, 0, 100, 50, 90) == (50, 0)


def test_rotate_point_180():
    assert _rotate_point(0, 0, 100, 50, 180) == (100, 50)


def test_rotate_point_270():
    # top-left corner moves to the bottom-left under a 90 counter-clockwise turn
    assert _rotate_point(0, 0, 100, 50, 270) == (0, 100)


def test_clamp_label_position_fits_above_box_when_there_is_room():
    left, top = _clamp_label_position(label_w=60, label_h=20, box_x1=100, box_y1=100, container_w=500, container_h=500)
    assert (left, top) == (100, 80)  # directly above the box, unclamped


def test_clamp_label_position_flips_below_top_edge_when_box_is_near_the_top():
    # box_y1=5 leaves no room for a 20px-tall label above it (top would be -15)
    left, top = _clamp_label_position(label_w=60, label_h=20, box_x1=100, box_y1=5, container_w=500, container_h=500)
    assert top == 5  # dropped to sit just inside the box's top edge instead
    assert top >= 0


def test_clamp_label_position_shifts_left_when_box_is_near_the_right_edge():
    left, top = _clamp_label_position(label_w=60, label_h=20, box_x1=480, box_y1=100, container_w=500, container_h=500)
    assert left == 440  # 500 - 60, flush with the right edge, not clipped
    assert left + 60 <= 500


def test_clamp_label_position_never_goes_negative_on_the_left():
    left, top = _clamp_label_position(label_w=600, label_h=20, box_x1=0, box_y1=100, container_w=500, container_h=500)
    assert left == 0  # wider than the whole container - clamp to the edge, not negative


def test_v_key_without_inference_host_flashes_not_configured(window):
    assert window.inference is None
    _press(window, Qt.Key.Key_V)
    assert window.face_overlay.isVisible() is False
    assert "not configured" in window.face_status_badge.text()


def test_v_key_shows_face_boxes_once_resolved(qapp, tmp_path):
    entries = _entries_with_real_images(tmp_path, n=1)
    responses = _fake_inference_responses(faces=FACES)
    with patch("photo_slideshow.geocode.requests.get", return_value=_fake_response()), \
         patch("photo_slideshow.inference.requests.post", side_effect=responses):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            remote_control_enabled=False,
            inference_host="192.168.1.109",
        )
        try:
            win._advance(entries[0], animate=False)
            _press(win, Qt.Key.Key_V)
            assert win.face_overlay.isVisible() is True
            assert win.timer.isActive() is False

            assert _wait_until(lambda: win.face_overlay._faces, qapp)
            assert win.face_overlay._faces == FACES
            # The status badge must stay visible once boxes are showing too,
            # not just while loading - otherwise there's no on-screen sign
            # the feature is even active once results are in.
            assert win.face_status_badge.isVisible() is True
            assert "2 found" in win.face_status_badge.text()

            _press(win, Qt.Key.Key_V)
            assert win.face_overlay.isVisible() is False
            assert win.face_status_badge.isVisible() is False
            assert win.timer.isActive() is True
        finally:
            win.close()


def test_face_status_badge_shows_none_found_when_no_faces_detected(window):
    window.inference = MagicMock()
    window.inference.lookup.return_value = InferenceResult(faces=[])
    entry = _entries(1)[0]

    window._render_faces(entry, [])

    assert window.face_status_badge.isVisible() is True
    assert "none found" in window.face_status_badge.text()


def test_face_overlay_skips_video_entries(window):
    window.inference = MagicMock()
    entry = _video_entry()
    window._update_face_overlay(entry)
    window.inference.lookup.assert_not_called()
    assert window.face_overlay._faces == []
    assert "videos" in window.face_status_badge.text()


def test_inference_resolved_refreshes_face_overlay_for_current_entry_only(window):
    window.inference = MagicMock()
    window.face_overlay_visible = True
    entry = _entries(1)[0]
    window.current_entry = entry
    window.inference.lookup.return_value = InferenceResult(faces=FACES)

    window._on_inference_resolved("/photos/other.jpg", InferenceResult(faces=FACES))  # a different photo - ignored
    assert window.face_overlay._faces == []

    window._on_inference_resolved(entry.path, InferenceResult(faces=FACES))
    assert window.face_overlay._faces == FACES


def test_render_faces_composes_exif_and_manual_rotation(window):
    entry = _entries(1)[0]
    entry.exif_orientation = 6  # needs a 90-degree correction
    window.rotation_by_path[entry.path] = 180  # plus a manual 180-degree rotation

    window._render_faces(entry, FACES)

    assert window.face_overlay._rotation == 270  # 90 + 180, wrapped mod 360


def test_position_face_overlay_centers_on_letterboxed_pixmap(window):
    window.resize(400, 300)
    window.image_label.setGeometry(window.rect())
    window.image_label.setPixmap(QPixmap(200, 100))

    window._position_face_overlay()

    geo = window.face_overlay.geometry()
    assert (geo.width(), geo.height()) == (200, 100)
    assert geo.x() == (400 - 200) // 2
    assert geo.y() == (300 - 100) // 2


# -- places service (hills / protected areas, 'l') ---------------------------

_SCAFELL = (54.4541, -3.2116)
_KESWICK = (54.6, -3.13)
_LONDON = (51.5, -0.12)


def _routed_get(place_payload=None):
    """requests is one shared module, so patching places' requests.get
    patches the geocoder's too - route by URL. Places requests fail unless
    a payload is given (everything in these tests is pre-cached anyway)."""
    def get(url, params=None, **kwargs):
        if "nominatim" in url:
            return _fake_response()
        if place_payload is None:
            raise requests.ConnectionError("not expected")
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = place_payload
        return resp
    return get


def _places_window(qapp, tmp_path, coords, geocoded=None, **kwargs):
    """A window with places_host set and a pre-seeded places cache, so no
    request is ever needed (requests.get is also patched to fail loudly
    for anything uncached, which the sweep then just gives up on)."""
    from photo_slideshow.geocode import cache_key

    entries = _entries_with_locations(tmp_path, coords)
    (tmp_path / "places-cache.json").write_text(json.dumps({
        cache_key(*_SCAFELL): {
            "hill": "Scafell Pike", "height_m": 978.07, "distance_m": 19,
            "areas": [{"name": "Lake District", "designation": "national_park"}],
        },
        cache_key(*_KESWICK): {
            "hill": None, "height_m": None, "distance_m": None,
            "areas": [{"name": "Lake District", "designation": "national_park"}],
        },
        cache_key(*_LONDON): {"hill": None, "height_m": None, "distance_m": None, "areas": []},
    }))
    geocode_cache_path = tmp_path / "geocode-cache.json"
    geocode_cache_path.write_text(json.dumps({cache_key(*k): v for k, v in (geocoded or {}).items()}))
    win = SlideshowWindow(
        entries=entries, interval_ms=100_000, fade_ms=0,
        geocode_cache_path=geocode_cache_path,
        user_agent="test-agent/1.0",
        download_enabled=False,
        remote_control_enabled=False,
        places_host="places.invalid",
        **kwargs,
    )
    return win, entries


def test_caption_prepends_places_result_to_geocoded_name(qapp, tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_routed_get()):
        win, entries = _places_window(qapp, tmp_path, [_SCAFELL], geocoded={_SCAFELL: "Seathwaite, United Kingdom"})
        try:
            assert win.caption_label.text().startswith(
                "Scafell Pike (978 m), Lake District · Seathwaite, United Kingdom  ·  "
            )
            win.toggle_exif()
            assert "Place: Scafell Pike (hill, 978 m, 19 m away); Lake District (national park)" in win.exif_content.text()
        finally:
            win.close()


def test_entered_location_still_replaces_the_places_result(qapp, tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_routed_get()):
        entries_path = str(tmp_path / "Pictures" / "0.jpg")
        win, entries = _places_window(qapp, tmp_path, [_SCAFELL], location_by_path={entries_path: "Grandma's garden"})
        try:
            assert win.caption_label.text().startswith("Grandma's garden  ·  ")
            assert "Scafell" not in win.caption_label.text()
        finally:
            win.close()


def test_l_picker_lists_only_places_areas_first(qapp, tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_routed_get()):
        win, entries = _places_window(qapp, tmp_path, [_SCAFELL, _KESWICK, _LONDON], geocoded={_LONDON: "London, United Kingdom"})
        try:
            _press(win, Qt.Key.Key_L)
            assert win.filter_panel.isVisible() is True
            text = win.filter_content.text()
            assert "Lake District (area)  (2)" in text
            assert "Scafell Pike (hill)  (1)" in text
            assert text.index("Lake District") < text.index("Scafell Pike")
            assert "London" not in text  # 'f' locations stay off the 'l' list
            _press(win, Qt.Key.Key_L)
            assert win.filter_panel.isVisible() is False
        finally:
            win.close()


def test_applying_a_place_filter_needs_no_inference_host(qapp, tmp_path):
    with patch("photo_slideshow.places.requests.get", side_effect=_routed_get()):
        win, entries = _places_window(qapp, tmp_path, [_SCAFELL, _KESWICK, _LONDON])
        try:
            assert win.classify is None
            _press(win, Qt.Key.Key_L)
            _press(win, Qt.Key.Key_Down)  # "Lake District (area)"
            _press(win, Qt.Key.Key_Return)
            assert [(s.label, s.kind) for s in win.active_filter] == [("Lake District", "area")]
            assert win._active_filter_count == 2
            assert win.current_entry.path in (entries[0].path, entries[1].path)
            assert "(f/l to change)" in win.filter_badge.text()
        finally:
            win.close()


def test_l_without_places_host_flashes_not_configured(window):
    _press(window, Qt.Key.Key_L)
    assert window.filter_panel.isVisible() is False
    assert "Place filter not configured" in window.filter_badge.text()


def test_place_suggestions_appear_once_the_sweep_resolves(qapp, tmp_path):
    entries = _entries_with_locations(tmp_path, [(56.7969, -5.0036)])
    with patch("photo_slideshow.places.requests.get", side_effect=_routed_get({
        "hill": {"near": True, "name": "Ben Nevis", "height_m": 1344.5, "distance_m": 5}, "areas": [],
    })):
        win = SlideshowWindow(
            entries=entries, interval_ms=100_000, fade_ms=0,
            geocode_cache_path=tmp_path / "geocode-cache.json",
            user_agent="test-agent/1.0",
            download_enabled=False,
            remote_control_enabled=False,
            places_host="places.invalid",
        )
        try:
            assert _wait_until(lambda: any(s.label == "Ben Nevis" for s in win._place_suggestions), qapp)
            assert _wait_until(lambda: "Ben Nevis (1344 m)" in win.caption_label.text(), qapp)
        finally:
            win.close()


def test_download_loader_fetches_from_resize_service_in_remote_library_mode(window):
    """Remote-library mode (kiwi): entry.path is relative to the resize
    service's library and doesn't exist locally, so the download QR's
    bytes must come from the service, not local disk."""
    entry = PhotoEntry(path="immich/2026/not-on-this-machine.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    window.resize_client = MagicMock()
    window.resize_client.get_original.return_value = b"from fedora"
    assert window._original_loader(entry)() == b"from fedora"

    # service down and no local copy: the service's error surfaces (-> 502), not a misleading 404
    window.resize_client.get_original.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError):
        window._original_loader(entry)()


def test_download_loader_falls_back_to_local_file_when_resize_service_fails(window, tmp_path):
    photo = tmp_path / "local.jpg"
    photo.write_bytes(b"local bytes")
    entry = PhotoEntry(path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    window.resize_client = MagicMock()
    window.resize_client.get_original.side_effect = KeyError(entry.path)
    assert window._original_loader(entry)() == b"local bytes"
