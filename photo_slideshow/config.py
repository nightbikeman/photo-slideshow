"""Settings resolution: CLI args override a YAML config file, which
overrides hardcoded defaults. Having a config file means a deployed
instance (systemd/Ansible) can be reconfigured by editing one file and
restarting the service, instead of re-templating the unit."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "photo-slideshow" / "config.yaml"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "photo-slideshow"


def load_config(path: Path | None) -> dict:
    """Reads a YAML config file. A missing file (whether explicitly named
    or the default path) just yields an empty config, not an error."""
    candidate = path or DEFAULT_CONFIG_PATH
    if not candidate.is_file():
        return {}
    data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    return data or {}


def parse_active_hours(spec: str | None) -> tuple[time, time] | None:
    """Parses "HH:MM-HH:MM" into a (start, end) pair of datetime.time.
    A range where start > end is treated as spanning midnight."""
    if not spec:
        return None
    try:
        start_str, end_str = spec.split("-", 1)
        start = time.fromisoformat(start_str.strip())
        end = time.fromisoformat(end_str.strip())
    except ValueError as exc:
        raise ValueError(f"invalid --active-hours {spec!r}, expected e.g. \"07:00-23:00\"") from exc
    return start, end


@dataclass
class Settings:
    dir: Path | None = None
    remote_library: bool = False
    interval: float = 8.0
    fade_ms: int = 600
    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE_DIR)
    rebuild_index: bool = False
    min_size: int = 640
    burst_thin_seconds: float = 5.0
    timelapse_max_frames: int = 20
    contact: str | None = None
    exclude: list[str] = field(default_factory=list)
    active_hours: tuple[time, time] | None = None
    download_enabled: bool = True
    download_port: int = 8420
    download_ttl: float = 300.0
    chromecast_name: str | None = None
    chromecast_port: int = 8421
    remote_control_enabled: bool = True
    remote_control_port: int = 8422
    web_viewer_port: int = 8423
    inference_host: str | None = None
    inference_image_port: int = 8092
    inference_scene_port: int = 8093
    inference_classify_port: int = 8095
    inference_orientation_port: int = 8096
    orientation_min_confidence: float = 0.6
    prefs_host: str | None = None
    prefs_port: int = 8098
    resize_host: str | None = None
    resize_port: int = 8424
    places_host: str | None = None
    places_port: int = 8100
    video_burst_seconds: float = 5.0
    video_burst_exclude_category: list[str] = field(default_factory=list)
    recent_count: int = 200


def resolve_settings(args: argparse.Namespace, config: dict) -> Settings:
    def pick(name: str, default):
        cli_value = getattr(args, name, None)
        if cli_value is not None:
            return cli_value
        if name in config and config[name] is not None:
            return config[name]
        return default

    remote_library = bool(pick("remote_library", False))
    photo_dir = pick("dir", None)
    if photo_dir is None and not remote_library:
        raise ValueError(
            "no photo directory given: pass --dir or set 'dir' in the config file "
            "(or set remote_library: true to fetch the library from --resize-host instead)"
        )

    exclude = list(config.get("exclude") or []) + list(args.exclude or [])
    video_burst_exclude_category = list(config.get("video_burst_exclude_category") or []) + list(
        args.video_burst_exclude_category or []
    )

    active_hours_spec = pick("active_hours", None)

    return Settings(
        dir=Path(photo_dir).expanduser() if photo_dir else None,
        remote_library=remote_library,
        interval=float(pick("interval", 8.0)),
        fade_ms=int(pick("fade_ms", 600)),
        cache_dir=Path(pick("cache_dir", DEFAULT_CACHE_DIR)).expanduser(),
        rebuild_index=bool(pick("rebuild_index", False)),
        min_size=int(pick("min_size", 640)),
        burst_thin_seconds=float(pick("burst_thin_seconds", 5.0)),
        timelapse_max_frames=int(pick("timelapse_max_frames", 20)),
        contact=pick("contact", None),
        exclude=exclude,
        active_hours=parse_active_hours(active_hours_spec),
        download_enabled=bool(pick("download_enabled", True)),
        download_port=int(pick("download_port", 8420)),
        download_ttl=float(pick("download_ttl", 300.0)),
        chromecast_name=pick("chromecast_name", None),
        chromecast_port=int(pick("chromecast_port", 8421)),
        remote_control_enabled=bool(pick("remote_control_enabled", True)),
        remote_control_port=int(pick("remote_control_port", 8422)),
        web_viewer_port=int(pick("web_viewer_port", 8423)),
        inference_host=pick("inference_host", None),
        inference_image_port=int(pick("inference_image_port", 8092)),
        inference_scene_port=int(pick("inference_scene_port", 8093)),
        inference_classify_port=int(pick("inference_classify_port", 8095)),
        inference_orientation_port=int(pick("inference_orientation_port", 8096)),
        orientation_min_confidence=float(pick("orientation_min_confidence", 0.6)),
        prefs_host=pick("prefs_host", None),
        prefs_port=int(pick("prefs_port", 8098)),
        resize_host=pick("resize_host", None),
        resize_port=int(pick("resize_port", 8424)),
        places_host=pick("places_host", None),
        places_port=int(pick("places_port", 8100)),
        video_burst_seconds=float(pick("video_burst_seconds", 5.0)),
        video_burst_exclude_category=video_burst_exclude_category,
        recent_count=int(pick("recent_count", 200)),
    )
