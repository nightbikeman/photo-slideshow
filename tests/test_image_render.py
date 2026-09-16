import io

import pytest
from PIL import Image

from photo_slideshow.image_render import render_captioned_image, render_error_placeholder
from photo_slideshow.indexer import PhotoEntry


def _make_photo_entry(tmp_path, is_video=False, exif_orientation=1):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (800, 600), color=(50, 100, 150)).save(photo)
    if is_video:
        return PhotoEntry(
            path=str(tmp_path / "clip.mp4"), mtime=0, size=0, taken_ts=None, lat=None, lon=None,
            display_path=str(photo), is_video=True,
        )
    return PhotoEntry(
        path=str(photo), mtime=0, size=0, taken_ts=None, lat=None, lon=None, width=800, height=600,
        exif_orientation=exif_orientation,
    )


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


def test_resize_client_result_is_returned_verbatim_for_photos(tmp_path):
    entry = _make_photo_entry(tmp_path)
    client = _FakeResizeClient(result=b"bytes-from-the-resize-service")

    result = render_captioned_image(entry, "caption", rotation=90, resize_client=client)

    assert result == b"bytes-from-the-resize-service"
    assert client.calls == [(entry.path, "caption", 90, True)]


def test_resize_client_failure_falls_back_to_local_rendering(tmp_path):
    entry = _make_photo_entry(tmp_path)
    client = _FakeResizeClient(exc=ConnectionError("fedora is down"))

    result = render_captioned_image(entry, "", resize_client=client)

    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"
    assert client.calls  # it was tried first


def test_resize_client_is_tried_for_videos_too(tmp_path):
    """A video's still-frame thumbnail is only resolvable by the resize
    service in remote-library mode (see resize_client.py's
    build_identity_relative_path_map) - render_captioned_image itself
    doesn't know which mode it's in, so it always tries resize_client and
    leaves the "can this actually be resolved" decision (and the fallback
    when it can't) to ResizeClient.render's own KeyError."""
    entry = _make_photo_entry(tmp_path, is_video=True)
    client = _FakeResizeClient(result=b"bytes-from-the-resize-service")

    result = render_captioned_image(entry, "caption", resize_client=client)

    assert result == b"bytes-from-the-resize-service"
    assert client.calls == [(entry.path, "caption", 0, True)]


def test_resize_client_failure_falls_back_to_local_rendering_for_videos(tmp_path):
    """Outside remote-library mode, ResizeClient.render can't resolve a
    video's (machine-local) thumbnail and raises - render_captioned_image
    must fall back to rendering it locally, same as any other resize_client
    failure."""
    entry = _make_photo_entry(tmp_path, is_video=True)
    client = _FakeResizeClient(exc=KeyError(entry.display_path))

    result = render_captioned_image(entry, "caption", resize_client=client)

    img = Image.open(io.BytesIO(result))
    assert img.size == (800, 600)


def test_no_resize_client_renders_locally(tmp_path):
    entry = _make_photo_entry(tmp_path)
    result = render_captioned_image(entry, "", resize_client=None)
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"


def test_correct_exif_true_bakes_in_exif_orientation(tmp_path):
    entry = _make_photo_entry(tmp_path, exif_orientation=6)  # 90 degrees clockwise needed

    img = Image.open(io.BytesIO(render_captioned_image(entry, "", correct_exif=True)))

    assert img.size == (600, 800), "orientation 6 should rotate the 800x600 source to 600x800"


def test_correct_exif_false_leaves_frame_as_decoded(tmp_path):
    entry = _make_photo_entry(tmp_path, exif_orientation=6)

    img = Image.open(io.BytesIO(render_captioned_image(entry, "", correct_exif=False)))

    assert img.size == (800, 600), "no EXIF correction should leave the source dimensions untouched"


def test_correct_exif_and_manual_rotation_combine(tmp_path):
    entry = _make_photo_entry(tmp_path, exif_orientation=6)  # +90

    img = Image.open(io.BytesIO(render_captioned_image(entry, "", rotation=90, correct_exif=True)))

    assert img.size == (800, 600), "90 (EXIF) + 90 (manual) = 180 degrees total, dimensions unchanged"


def test_correct_exif_passed_through_to_resize_client(tmp_path):
    entry = _make_photo_entry(tmp_path)
    client = _FakeResizeClient(result=b"bytes")

    render_captioned_image(entry, "", rotation=0, resize_client=client, correct_exif=False)

    assert client.calls == [(entry.path, "", 0, False)]


def test_render_error_placeholder_is_a_valid_jpeg():
    data = render_error_placeholder("Photo unavailable - resize service unreachable")
    img = Image.open(io.BytesIO(data))
    assert img.format == "JPEG"
    assert img.size == (1280, 720)


def test_render_captioned_image_raises_when_resize_client_fails_and_no_local_file_exists():
    """Remote-library mode: entry.path is an opaque relative id, not a real
    local path - when the resize client also fails, there's nothing left
    to fall back to, so this must raise (not silently return garbage) for
    the caller to catch and show a placeholder (see render_error_placeholder)."""
    entry = PhotoEntry(path="Pictures/nope.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    client = _FakeResizeClient(exc=ConnectionError("fedora is down"))

    with pytest.raises(OSError):
        render_captioned_image(entry, "", resize_client=client)
