from pathlib import Path

import pytest

from resize_main import parse_roots


def test_bare_path_is_the_default_root(tmp_path):
    roots = parse_roots([str(tmp_path)])
    assert roots == {None: tmp_path}


def test_name_equals_path_is_a_named_root(tmp_path):
    roots = parse_roots([f"immich={tmp_path}"])
    assert roots == {"immich": tmp_path}


def test_default_root_plus_named_root(tmp_path):
    default_dir = tmp_path / "default"
    named_dir = tmp_path / "named"
    default_dir.mkdir()
    named_dir.mkdir()

    roots = parse_roots([f"immich={named_dir}", str(default_dir)])

    assert roots == {"immich": named_dir, None: default_dir}
    assert list(roots) == ["immich", None], "order (= dedup priority) must be preserved"


def test_two_bare_default_roots_is_rejected(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    with pytest.raises(SystemExit):
        parse_roots([str(a), str(b)])


def test_duplicate_named_root_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        parse_roots([f"immich={tmp_path}", f"immich={tmp_path}"])


def test_empty_name_before_equals_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        parse_roots([f"={tmp_path}"])


def test_name_with_slash_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        parse_roots([f"im/mich={tmp_path}"])


def test_nonexistent_path_is_rejected():
    with pytest.raises(SystemExit):
        parse_roots(["/no/such/directory/at/all"])


def test_expands_user_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    roots = parse_roots(["~"])
    assert roots == {None: Path(tmp_path)}
