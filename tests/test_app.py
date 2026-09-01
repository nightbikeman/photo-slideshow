from datetime import time as dt_time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from photo_slideshow import app as app_mod
from photo_slideshow.app import Playlist, SlideshowWindow
from photo_slideshow.indexer import PhotoEntry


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


# -- QR download overlay --------------------------------------------------

def _entries_with_real_files(tmp_path, n=3) -> list[PhotoEntry]:
    entries = []
    for i in range(n):
        p = tmp_path / f"photo{i}.jpg"
        p.write_bytes(f"fake jpeg {i}".encode())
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
    from PIL import Image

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
            assert win.remote_control.get_state() == {"paused": False, "casting": False, "cast_available": True}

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
