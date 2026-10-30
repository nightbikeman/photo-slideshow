import argparse
from datetime import time as dt_time
from pathlib import Path

import pytest

from photo_slideshow.config import Settings, load_config, parse_active_hours, resolve_settings


def _args(**overrides) -> argparse.Namespace:
    base = dict(
        dir=None, interval=None, fade_ms=None, cache_dir=None,
        rebuild_index=None, min_size=None, burst_thin_seconds=None, timelapse_max_frames=None, contact=None,
        exclude=None, active_hours=None,
        inference_host=None, inference_image_port=None, inference_scene_port=None,
        inference_classify_port=None,
        inference_orientation_port=None, orientation_min_confidence=None,
        prefs_host=None, prefs_port=None,
        places_host=None, places_port=None,
        video_burst_seconds=None, video_burst_exclude_category=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_load_config_missing_file_is_empty(tmp_path):
    assert load_config(tmp_path / "does-not-exist.yaml") == {}


def test_load_config_reads_yaml(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dir: /photos\ninterval: 12\n")
    assert load_config(config_path) == {"dir": "/photos", "interval": 12}


def test_cli_overrides_config_overrides_default(tmp_path):
    config = {"dir": "/from-config", "interval": 20}

    # nothing on the CLI: config file wins over the hardcoded default
    settings = resolve_settings(_args(), config)
    assert settings.dir == Path("/from-config")
    assert settings.interval == 20.0

    # CLI wins over both
    settings = resolve_settings(_args(dir="/from-cli", interval=5.0), config)
    assert settings.dir == Path("/from-cli")
    assert settings.interval == 5.0

    # neither CLI nor config sets fade_ms: hardcoded default applies
    assert settings.fade_ms == 600


def test_missing_dir_raises():
    with pytest.raises(ValueError):
        resolve_settings(_args(), {})


def test_exclude_unions_cli_and_config():
    config = {"exclude": ["Trash"]}
    settings = resolve_settings(_args(dir="/photos", exclude=["Screenshots"]), config)
    assert settings.exclude == ["Trash", "Screenshots"]


def test_parse_active_hours_normal_range():
    assert parse_active_hours("07:00-23:00") == (dt_time(7, 0), dt_time(23, 0))


def test_parse_active_hours_overnight_range():
    assert parse_active_hours("20:00-06:00") == (dt_time(20, 0), dt_time(6, 0))


def test_parse_active_hours_none_is_none():
    assert parse_active_hours(None) is None
    assert parse_active_hours("") is None


def test_parse_active_hours_invalid_raises():
    with pytest.raises(ValueError):
        parse_active_hours("garbage")


def test_inference_host_defaults_to_disabled():
    settings = resolve_settings(_args(dir="/photos"), {})
    assert settings.inference_host is None
    assert settings.inference_image_port == 8092
    assert settings.inference_scene_port == 8093
    assert settings.inference_classify_port == 8095
    assert settings.inference_orientation_port == 8096
    assert settings.orientation_min_confidence == 0.6


def test_inference_host_from_config_and_cli():
    config = {"inference_host": "192.168.1.109"}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.inference_host == "192.168.1.109"

    settings = resolve_settings(_args(dir="/photos", inference_host="10.0.0.5", inference_scene_port=9000), config)
    assert settings.inference_host == "10.0.0.5"
    assert settings.inference_scene_port == 9000


def test_burst_thin_seconds_from_config_and_cli():
    config = {"burst_thin_seconds": 30}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.burst_thin_seconds == 30.0

    settings = resolve_settings(_args(dir="/photos", burst_thin_seconds=0), config)
    assert settings.burst_thin_seconds == 0.0


def test_timelapse_max_frames_default_config_and_cli():
    assert resolve_settings(_args(dir="/photos"), {}).timelapse_max_frames == 20

    config = {"timelapse_max_frames": 8}
    assert resolve_settings(_args(dir="/photos"), config).timelapse_max_frames == 8
    assert resolve_settings(_args(dir="/photos", timelapse_max_frames=0), config).timelapse_max_frames == 0


def test_inference_classify_port_from_config_and_cli():
    config = {"inference_classify_port": 9095}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.inference_classify_port == 9095

    settings = resolve_settings(_args(dir="/photos", inference_classify_port=9200), config)
    assert settings.inference_classify_port == 9200


def test_orientation_settings_from_config_and_cli():
    config = {"inference_orientation_port": 9096, "orientation_min_confidence": 0.75}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.inference_orientation_port == 9096
    assert settings.orientation_min_confidence == 0.75

    settings = resolve_settings(
        _args(dir="/photos", inference_orientation_port=9300, orientation_min_confidence=0.9), config
    )
    assert settings.inference_orientation_port == 9300
    assert settings.orientation_min_confidence == 0.9


def test_prefs_settings_from_config_and_cli():
    settings = resolve_settings(_args(dir="/photos"), {})
    assert settings.prefs_host is None
    assert settings.prefs_port == 8098

    config = {"prefs_host": "192.168.1.109", "prefs_port": 9098}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.prefs_host == "192.168.1.109"
    assert settings.prefs_port == 9098

    settings = resolve_settings(_args(dir="/photos", prefs_host="10.0.0.5", prefs_port=9200), config)
    assert settings.prefs_host == "10.0.0.5"
    assert settings.prefs_port == 9200


def test_remote_library_defaults_to_false_and_requires_dir():
    settings = resolve_settings(_args(dir="/photos"), {})
    assert settings.remote_library is False

    with pytest.raises(ValueError):
        resolve_settings(_args(), {})


def test_remote_library_allows_missing_dir():
    settings = resolve_settings(_args(remote_library=True), {})
    assert settings.remote_library is True
    assert settings.dir is None


def test_remote_library_from_config_file():
    config = {"remote_library": True}
    settings = resolve_settings(_args(), config)
    assert settings.remote_library is True
    assert settings.dir is None


def test_resize_host_defaults_to_disabled():
    settings = resolve_settings(_args(dir="/photos"), {})
    assert settings.resize_host is None
    assert settings.resize_port == 8424


def test_resize_host_from_config_and_cli():
    config = {"resize_host": "192.168.1.109"}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.resize_host == "192.168.1.109"

    settings = resolve_settings(_args(dir="/photos", resize_host="10.0.0.5", resize_port=9424), config)
    assert settings.resize_host == "10.0.0.5"
    assert settings.resize_port == 9424


def test_places_settings_default_off_and_from_config_and_cli():
    settings = resolve_settings(_args(dir="/photos"), {})
    assert settings.places_host is None
    assert settings.places_port == 8100

    config = {"places_host": "192.168.1.109", "places_port": 9100}
    settings = resolve_settings(_args(dir="/photos"), config)
    assert settings.places_host == "192.168.1.109"
    assert settings.places_port == 9100

    settings = resolve_settings(_args(dir="/photos", places_host="10.0.0.1", places_port=9200), config)
    assert settings.places_host == "10.0.0.1"
    assert settings.places_port == 9200
