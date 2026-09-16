import sys

import pytest

from bhudrishti.data.credentials import check_netrc

SECRET = "hunter2-do-not-leak"


@pytest.fixture(autouse=True)
def _no_netrc_env(monkeypatch):
    monkeypatch.delenv("NETRC", raising=False)


def test_missing_file(tmp_path):
    status = check_netrc(home=tmp_path)
    assert not status.ready
    assert "No .netrc" in status.message


def test_entry_found_and_secret_not_exposed(tmp_path):
    f = tmp_path / ".netrc"
    f.write_text(f"machine urs.earthdata.nasa.gov\n  login someone\n  password {SECRET}\n")
    if sys.platform != "win32":
        f.chmod(0o600)
    status = check_netrc(home=tmp_path)
    assert status.ready
    assert SECRET not in repr(status)
    assert "someone" not in repr(status)


def test_windows_underscore_name_is_accepted(tmp_path):
    f = tmp_path / "_netrc"
    f.write_text("machine urs.earthdata.nasa.gov login a password b\n")
    if sys.platform != "win32":
        f.chmod(0o600)
    assert check_netrc(home=tmp_path).ready


def test_other_hosts_do_not_count(tmp_path):
    (tmp_path / ".netrc").write_text("machine example.com login a password b\n")
    status = check_netrc(home=tmp_path)
    assert not status.ready
    assert "no 'machine urs.earthdata.nasa.gov' entry" in status.message


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions only")
def test_world_readable_file_is_flagged(tmp_path):
    f = tmp_path / ".netrc"
    f.write_text("machine urs.earthdata.nasa.gov login a password b\n")
    f.chmod(0o644)
    status = check_netrc(home=tmp_path)
    assert not status.permissions_ok
    assert "chmod 600" in status.message
