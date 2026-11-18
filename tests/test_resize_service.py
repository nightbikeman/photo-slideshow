import io
import json
import threading
import urllib.error
import urllib.request

import piexif
import pytest
from PIL import Image

from photo_slideshow.indexer import PhotoEntry
from photo_slideshow.resize_client import ResizeClient, build_identity_relative_path_map
from photo_slideshow.resize_service import ResizeServer


@pytest.fixture
def resize_root(tmp_path):
    root = tmp_path / "library"
    (root / "sub").mkdir(parents=True)
    Image.new("RGB", (800, 600), color=(10, 20, 30)).save(root / "sub" / "photo.jpg")
    return root


def _start(roots):
    srv = ResizeServer(("127.0.0.1", 0), roots)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv


@pytest.fixture
def server(resize_root):
    srv = _start({"root": resize_root})
    yield srv
    srv.shutdown()
    srv.server_close()


def _get(port, path, timeout=5):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout)


def _post_path(port, path, timeout=5):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"", method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def _post(port, payload: dict, timeout=5):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/render",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def test_render_returns_a_valid_jpeg(server):
    port = server.server_address[1]
    resp = _post(port, {"path": "root/sub/photo.jpg", "caption": "", "rotation": 0})
    assert resp.status == 200
    assert resp.headers["Content-Type"] == "image/jpeg"
    img = Image.open(io.BytesIO(resp.read()))
    assert img.format == "JPEG"
    assert img.size == (800, 600)


def test_render_applies_rotation(server):
    port = server.server_address[1]
    resp = _post(port, {"path": "root/sub/photo.jpg", "rotation": 90})
    img = Image.open(io.BytesIO(resp.read()))
    assert img.size == (600, 800)


def test_render_applies_caption(server, resize_root):
    port = server.server_address[1]
    plain = Image.open(io.BytesIO(_post(port, {"path": "root/sub/photo.jpg", "rotation": 0}).read()))
    captioned = Image.open(io.BytesIO(_post(port, {"path": "root/sub/photo.jpg", "caption": "hello", "rotation": 0}).read()))
    assert plain.tobytes() != captioned.tobytes()


def test_render_corrects_exif_orientation_by_default(server, resize_root):
    sideways = resize_root / "sideways.jpg"
    Image.new("RGB", (800, 600)).save(sideways, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}}))

    resp = _post(server.server_address[1], {"path": "root/sideways.jpg", "rotation": 0})
    img = Image.open(io.BytesIO(resp.read()))
    assert img.size == (600, 800), "orientation 6 should be corrected by default (correct_exif defaults to true)"


def test_render_with_correct_exif_false_skips_correction(server, resize_root):
    sideways = resize_root / "sideways.jpg"
    Image.new("RGB", (800, 600)).save(sideways, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}}))

    resp = _post(server.server_address[1], {"path": "root/sideways.jpg", "rotation": 0, "correct_exif": False})
    img = Image.open(io.BytesIO(resp.read()))
    assert img.size == (800, 600), "correct_exif=false should leave the frame exactly as decoded"


def test_path_traversal_is_rejected(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "../../etc/passwd", "rotation": 0})
    assert exc_info.value.code == 403


def test_path_traversal_within_a_named_root_is_rejected(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "root/../../../etc/passwd", "rotation": 0})
    assert exc_info.value.code == 403


def test_unrecognized_root_name_is_rejected_when_multiple_roots_are_configured(multi_server):
    """A single-root deployment falls back to treating an unrecognized
    leading segment as part of a path relative to its one root (backward
    compat for a non-`--remote-library` client - see
    _resolve_relative_path's docstring), so this specific 403 only applies
    once there's more than one root and no single implicit fallback."""
    port = multi_server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "nope/only_in_hi.jpg", "rotation": 0})
    assert exc_info.value.code == 403


def test_absolute_path_outside_root_is_rejected(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "/etc/passwd", "rotation": 0})
    assert exc_info.value.code == 403


def test_missing_file_is_404(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "root/sub/nope.jpg", "rotation": 0})
    assert exc_info.value.code == 404


def test_path_with_no_root_segment_is_404(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "root", "rotation": 0})
    assert exc_info.value.code == 404


def test_malformed_body_is_400(server):
    port = server.server_address[1]
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/render", data=b"not json", method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=5)
    assert exc_info.value.code == 400


def test_missing_path_key_is_400(server):
    port = server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"rotation": 0})
    assert exc_info.value.code == 400


def test_unknown_route_is_404(server):
    port = server.server_address[1]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/nope", data=b"{}", method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=5)
    assert exc_info.value.code == 404


# -- ResizeClient talking to a real ResizeServer -----------------------------


def test_resize_client_round_trip(server, resize_root):
    port = server.server_address[1]
    entry = PhotoEntry(path=str(resize_root / "sub" / "photo.jpg"), mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    client = ResizeClient("127.0.0.1", port, {entry.path: "root/sub/photo.jpg"})

    data = client.render(entry, "", 0)

    img = Image.open(io.BytesIO(data))
    assert img.format == "JPEG"
    assert img.size == (800, 600)


def test_resize_client_raises_keyerror_for_unmapped_entry(server, resize_root):
    port = server.server_address[1]
    entry = PhotoEntry(path=str(resize_root / "sub" / "photo.jpg"), mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    client = ResizeClient("127.0.0.1", port, {})  # no mapping for this entry

    with pytest.raises(KeyError):
        client.render(entry, "", 0)


# -- /index -----------------------------------------------------------------


def test_index_finds_library_photos(server, resize_root):
    Image.new("RGB", (800, 600)).save(resize_root / "second.jpg")

    data = json.loads(_get(server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}

    # Prefixed with the root's name, matching /render's own path contract -
    # so a remote-library client can send these straight back with no
    # separate translation of its own (see resize_service.py's _handle_index).
    assert "root/sub/photo.jpg" in paths
    assert "root/second.jpg" in paths
    assert len(data["entries"]) == 2


def test_index_excludes_its_own_cache_directory(server, resize_root):
    port = server.server_address[1]
    _get(port, "/index").read()  # build once so the cache dir exists on disk

    stray = server.cache_dirs["root"] / "stray.jpg"
    Image.new("RGB", (100, 100)).save(stray)

    data = json.loads(_post_path(port, "/index/rebuild").read())
    paths = {e["path"] for e in data["entries"]}
    assert not any("resize-service-cache" in p for p in paths)


def test_index_excludes_legacy_cache_directory_name(server, resize_root):
    legacy = resize_root / ".photo-slideshow-index-cache"
    legacy.mkdir()
    Image.new("RGB", (100, 100)).save(legacy / "old_thumb.jpg")

    data = json.loads(_get(server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert not any(".photo-slideshow-index-cache" in p for p in paths)


def test_index_is_cached_between_calls(server, resize_root):
    port = server.server_address[1]
    first = json.loads(_get(port, "/index").read())

    Image.new("RGB", (800, 600)).save(resize_root / "added_after_first_index.jpg")
    second = json.loads(_get(port, "/index").read())

    assert len(second["entries"]) == len(first["entries"]), "a plain GET /index shouldn't rescan"


def test_index_rebuild_picks_up_new_files(server, resize_root):
    port = server.server_address[1]
    _get(port, "/index").read()

    Image.new("RGB", (800, 600)).save(resize_root / "added_after_first_index.jpg")
    rebuilt = json.loads(_post_path(port, "/index/rebuild").read())

    assert any(e["path"].endswith("added_after_first_index.jpg") for e in rebuilt["entries"])


def test_resize_client_get_index_round_trips_to_photo_entries(server, resize_root):
    client = ResizeClient("127.0.0.1", server.server_address[1], {})
    entries = client.get_index()
    assert any(e.path == "root/sub/photo.jpg" for e in entries)
    assert all(hasattr(e, "exif_orientation") for e in entries)


def test_render_reuses_indexed_entrys_orientation(server, resize_root, monkeypatch):
    sideways = resize_root / "sideways.jpg"
    Image.new("RGB", (800, 600)).save(sideways, exif=piexif.dump({"0th": {piexif.ImageIFD.Orientation: 6}}))
    port = server.server_address[1]
    _get(port, "/index").read()  # warm the index

    import photo_slideshow.resize_service as resize_service_mod
    calls = []
    monkeypatch.setattr(
        resize_service_mod, "exif_orientation", lambda p: calls.append(p) or 1
    )

    resp = _post(port, {"path": "root/sideways.jpg", "rotation": 0})
    img = Image.open(io.BytesIO(resp.read()))
    assert img.size == (600, 800), "should still correct using the indexed entry's orientation"
    assert not calls, "shouldn't re-read EXIF from disk once the index already knows the orientation"


# -- /exif and /video-metadata ------------------------------------------


def test_exif_endpoint_returns_tags(server, resize_root):
    tagged = resize_root / "tagged.jpg"
    Image.new("RGB", (10, 10)).save(tagged, exif=piexif.dump({"0th": {piexif.ImageIFD.Make: b"TestCam"}}))

    data = json.loads(_get(server.server_address[1], "/exif?path=root/tagged.jpg").read())
    assert any(name == "Make" for name, _value in data["rows"])


def test_exif_endpoint_404s_for_missing_file(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/exif?path=root/nope.jpg")
    assert exc_info.value.code == 404


def test_exif_endpoint_403s_for_path_outside_root(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/exif?path=root/../../../etc/passwd")
    assert exc_info.value.code == 403


def test_exif_endpoint_403s_for_unrecognized_root(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/exif?path=../../etc/passwd")
    assert exc_info.value.code == 403


def test_exif_endpoint_400s_without_path_param(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/exif")
    assert exc_info.value.code == 400


def test_video_metadata_endpoint_is_reachable(server, resize_root):
    # read_video_metadata_dump is best-effort and never raises - a non-video
    # file (or no ffprobe installed) just yields an empty row list, which is
    # enough to prove the endpoint/plumbing works without needing a real video.
    fake_video = resize_root / "clip.mp4"
    fake_video.write_bytes(b"not a real video")

    data = json.loads(_get(server.server_address[1], "/video-metadata?path=root/clip.mp4").read())
    assert data["rows"] == []


def test_index_entries_are_directly_usable_with_an_identity_map_client(server, resize_root):
    """Remote-library mode's whole point: a client with no local filesystem
    view of the library at all can still render/inspect any photo /index
    gave it, by mapping each entry's (already-relative) path to itself -
    see app.py/web_viewer.py's `photo_root is None` branch."""
    port = server.server_address[1]
    entries = ResizeClient("127.0.0.1", port, {}).get_index()
    identity_map = {e.path: e.path for e in entries}
    client = ResizeClient("127.0.0.1", port, identity_map)

    entry = next(e for e in entries if e.path == "root/sub/photo.jpg")
    img = Image.open(io.BytesIO(client.render(entry, "", 0)))
    assert img.size == (800, 600)


def test_video_thumbnail_is_resolvable_via_identity_map(server, resize_root):
    """Regression test for a real bug: in remote-library mode, a video's
    still-frame thumbnail lives under the *server's* root (extracted there
    by its own build_index), not the client's - so it must be resolvable
    the same way a plain photo is, keyed by entry.display_path rather than
    entry.path (see build_identity_relative_path_map and
    ResizeClient.render's use of entry.display_source)."""
    thumbs_dir = resize_root / ".resize-service-cache" / "thumbs"
    thumbs_dir.mkdir(parents=True)
    Image.new("RGB", (400, 300), color=(1, 2, 3)).save(thumbs_dir / "thumb.jpg")

    entry = PhotoEntry(
        path="root/clip.mp4", mtime=0, size=0, taken_ts=None, lat=None, lon=None,
        display_path="root/.resize-service-cache/thumbs/thumb.jpg", is_video=True,
    )
    client = ResizeClient("127.0.0.1", server.server_address[1], build_identity_relative_path_map([entry]))

    img = Image.open(io.BytesIO(client.render(entry, "", 0)))
    assert img.size == (400, 300)


def test_original_endpoint_returns_the_untouched_file(server, resize_root):
    resp = _get(server.server_address[1], "/original?path=root/sub/photo.jpg")
    assert resp.headers["Content-Type"] == "image/jpeg"
    assert resp.read() == (resize_root / "sub" / "photo.jpg").read_bytes()


def test_original_endpoint_404s_for_missing_file(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/original?path=root/nope.jpg")
    assert exc_info.value.code == 404


def test_original_endpoint_403s_for_path_outside_root(server):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get(server.server_address[1], "/original?path=root/../../../etc/passwd")
    assert exc_info.value.code == 403


def test_resize_client_get_original_round_trip(server, resize_root):
    entries = [PhotoEntry(path="root/sub/photo.jpg", mtime=0, size=0, taken_ts=None, lat=None, lon=None)]
    client = ResizeClient("127.0.0.1", server.server_address[1], build_identity_relative_path_map(entries))
    assert client.get_original(entries[0]) == (resize_root / "sub" / "photo.jpg").read_bytes()


def test_resize_client_get_exif_round_trip(server, resize_root):
    tagged = resize_root / "tagged.jpg"
    Image.new("RGB", (10, 10)).save(tagged, exif=piexif.dump({"0th": {piexif.ImageIFD.Make: b"TestCam"}}))
    entry = PhotoEntry(path=str(tagged), mtime=0, size=0, taken_ts=None, lat=None, lon=None)
    client = ResizeClient("127.0.0.1", server.server_address[1], {entry.path: "root/tagged.jpg"})

    rows = client.get_exif(entry)
    assert any(name == "Make" for name, _value in rows)


# -- multiple roots, dedup ----------------------------------------------


@pytest.fixture
def two_roots(tmp_path):
    """Two library roots sharing one duplicate (byte-identical) photo, plus
    one unique photo each - `hi` is the higher-priority root (first wins),
    `lo` the lower-priority fallback."""
    hi = tmp_path / "hi"
    lo = tmp_path / "lo"
    hi.mkdir()
    lo.mkdir()

    dup_bytes = io.BytesIO()
    Image.new("RGB", (800, 600), color=(1, 2, 3)).save(dup_bytes, format="JPEG")
    dup_bytes = dup_bytes.getvalue()
    (hi / "dup.jpg").write_bytes(dup_bytes)
    (lo / "dup_in_lo.jpg").write_bytes(dup_bytes)  # same content, different name/root

    Image.new("RGB", (100, 100), color=(4, 5, 6)).save(hi / "only_in_hi.jpg")
    Image.new("RGB", (100, 100), color=(7, 8, 9)).save(lo / "only_in_lo.jpg")

    return hi, lo


@pytest.fixture
def multi_server(two_roots):
    hi, lo = two_roots
    srv = _start({"hi": hi, "lo": lo})
    yield srv
    srv.shutdown()
    srv.server_close()


def test_multi_root_index_merges_unique_entries(multi_server):
    data = json.loads(_get(multi_server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert "hi/only_in_hi.jpg" in paths
    assert "lo/only_in_lo.jpg" in paths


def test_multi_root_index_dedupes_by_content_prefers_higher_priority_root(multi_server):
    data = json.loads(_get(multi_server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert "hi/dup.jpg" in paths
    assert "lo/dup_in_lo.jpg" not in paths
    # exactly 3 surviving entries: hi/dup.jpg, hi/only_in_hi.jpg, lo/only_in_lo.jpg
    assert len(data["entries"]) == 3


def test_multi_root_render_routes_to_the_correct_root(multi_server, two_roots):
    hi, lo = two_roots
    port = multi_server.server_address[1]

    hi_resp = _post(port, {"path": "hi/only_in_hi.jpg", "rotation": 0})
    assert Image.open(io.BytesIO(hi_resp.read())).size == (100, 100)

    lo_resp = _post(port, {"path": "lo/only_in_lo.jpg", "rotation": 0})
    assert Image.open(io.BytesIO(lo_resp.read())).size == (100, 100)


def test_multi_root_exif_routes_to_the_correct_root(multi_server, two_roots):
    hi, lo = two_roots
    tagged = lo / "tagged.jpg"
    Image.new("RGB", (10, 10)).save(tagged, exif=piexif.dump({"0th": {piexif.ImageIFD.Make: b"TestCam"}}))

    data = json.loads(_get(multi_server.server_address[1], "/exif?path=lo/tagged.jpg").read())
    assert any(name == "Make" for name, _value in data["rows"])


def test_multi_root_traversal_across_roots_is_rejected(multi_server):
    port = multi_server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "hi/../lo/only_in_lo.jpg", "rotation": 0})
    assert exc_info.value.code == 403


def test_index_rebuild_with_root_param_rebuilds_only_that_root(multi_server, two_roots):
    hi, lo = two_roots
    port = multi_server.server_address[1]
    _get(port, "/index").read()  # warm both roots

    Image.new("RGB", (50, 50)).save(hi / "added_to_hi.jpg")
    Image.new("RGB", (50, 50)).save(lo / "added_to_lo.jpg")

    rebuilt = json.loads(_post_path(port, "/index/rebuild?root=hi").read())
    paths = {e["path"] for e in rebuilt["entries"]}

    assert "hi/added_to_hi.jpg" in paths
    assert "lo/added_to_lo.jpg" not in paths, "only the named root should have been rescanned"


def test_index_rebuild_with_unknown_root_param_is_400(multi_server):
    port = multi_server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post_path(port, "/index/rebuild?root=nope")
    assert exc_info.value.code == 400


# -- default (unnamed) root - upgrade/prefs-continuity compatibility -------


@pytest.fixture
def default_server(resize_root):
    """A server with only the *default* (unnamed) root - the exact shape a
    single-root deployment has always had, and so what every already-
    running deployment looks like before a second, named root is ever
    added alongside it."""
    srv = _start({None: resize_root})
    yield srv
    srv.shutdown()
    srv.server_close()


def test_default_root_index_serves_unprefixed_paths(default_server):
    data = json.loads(_get(default_server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert paths == {"sub/photo.jpg"}


def test_default_root_render_accepts_unprefixed_path(default_server):
    port = default_server.server_address[1]
    resp = _post(port, {"path": "sub/photo.jpg", "rotation": 0})
    assert Image.open(io.BytesIO(resp.read())).size == (800, 600)


def test_default_root_traversal_is_rejected(default_server):
    port = default_server.server_address[1]
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post(port, {"path": "../../../etc/passwd", "rotation": 0})
    assert exc_info.value.code == 403


@pytest.fixture
def mixed_roots(tmp_path):
    """A default (unnamed) root plus one named root, sharing one
    byte-identical duplicate - mirrors the real deployment shape: an
    existing, already-deployed root kept as the default (so its served
    paths, and the prefs keyed by them, don't move) plus a new named
    source (e.g. Immich) layered on top."""
    default_root = tmp_path / "existing"
    named_root = tmp_path / "immich"
    default_root.mkdir()
    named_root.mkdir()

    dup_bytes = io.BytesIO()
    Image.new("RGB", (640, 480), color=(3, 1, 4)).save(dup_bytes, format="JPEG")
    dup_bytes = dup_bytes.getvalue()
    (default_root / "old_name.jpg").write_bytes(dup_bytes)
    (named_root / "new_name.jpg").write_bytes(dup_bytes)

    Image.new("RGB", (50, 50), color=(5, 6, 7)).save(default_root / "only_in_default.jpg")
    Image.new("RGB", (50, 50), color=(8, 9, 10)).save(named_root / "only_in_named.jpg")

    return default_root, named_root


@pytest.fixture
def mixed_server(mixed_roots):
    default_root, named_root = mixed_roots
    # named root listed first = highest dedup priority, matching the real
    # "a newer named source should win over the pre-existing default root"
    # deployment shape (see README's "About the resize service").
    srv = _start({"immich": named_root, None: default_root})
    yield srv
    srv.shutdown()
    srv.server_close()


def test_mixed_roots_default_root_entries_stay_unprefixed(mixed_server):
    data = json.loads(_get(mixed_server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert "only_in_default.jpg" in paths  # no prefix at all
    assert "immich/only_in_named.jpg" in paths


def test_mixed_roots_named_root_wins_duplicate_over_default_root(mixed_server):
    data = json.loads(_get(mixed_server.server_address[1], "/index").read())
    paths = {e["path"] for e in data["entries"]}
    assert "immich/new_name.jpg" in paths
    assert "old_name.jpg" not in paths  # the default root's copy lost the dedup


def test_mixed_roots_default_root_path_unchanged_by_adding_a_named_root(resize_root):
    """The core compatibility guarantee this whole default-root design
    exists for: a photo's served path (and so the prefs key already saved
    against it) under the default root is identical whether or not a
    second, named root is also configured - adding Immich alongside an
    existing deployment must never move an existing photo's served path."""
    solo = _start({None: resize_root})
    try:
        solo_paths = {e["path"] for e in json.loads(_get(solo.server_address[1], "/index").read())["entries"]}
    finally:
        solo.shutdown()
        solo.server_close()

    (resize_root.parent / "other").mkdir()
    with_named = _start({"immich": resize_root.parent / "other", None: resize_root})
    try:
        combined_paths = {e["path"] for e in json.loads(_get(with_named.server_address[1], "/index").read())["entries"]}
    finally:
        with_named.shutdown()
        with_named.server_close()

    assert "sub/photo.jpg" in solo_paths
    assert "sub/photo.jpg" in combined_paths


def test_resize_server_rejects_empty_roots():
    with pytest.raises(ValueError):
        ResizeServer(("127.0.0.1", 0), {})


def test_resize_server_rejects_root_name_with_slash(tmp_path):
    with pytest.raises(ValueError):
        ResizeServer(("127.0.0.1", 0), {"bad/name": tmp_path})
