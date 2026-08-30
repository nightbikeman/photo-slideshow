import argparse
from datetime import time as dt_time
from pathlib import Path

import pytest

from photo_slideshow.config import Settings, load_config, parse_active_hours, resolve_settings


def _args(**overrides) -> argparse.Namespace:
    base = dict(
        dir=None, interval=None, fade_ms=None, cache_dir=None,
        rebuild_index=None, min_size=None, contact=None,
        exclude=None, active_hours=None,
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
