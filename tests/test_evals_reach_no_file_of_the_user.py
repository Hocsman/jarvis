"""The evals that run the real chat model reach no file in the user's home.

``real_model_config`` (``evals/conftest.py``) blanks every setting that
describes the user (``test_evals_take_nothing_of_the_user.py``), but
settings do not fence the file system. ``localFiles`` roots itself at the
home folder, so an eval that offers every tool would let the model read the
user's files, or write and delete them, and send what it read to the
provider with the turn. The location helpers read the places the user was
last found from a cache in the home folder when they are imported, and the
weather tool asks them for a place whether location is on or not.

So the fixture points the home folder at the eval's sandbox for the rest of
the test, and sets aside what the location helpers loaded from the real one
(``settings_for_the_real_model`` in ``evals/helpers.py``). These tests give
the user a home of their own, invented, check that a tool reaches it without
the fence, then that nothing a tool resolves under the fence lands in it.

Every value below is invented.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.helpers import (
    fence_the_home, settings_for_the_real_model, settings_without_the_user,
)

_NOTE = "notes-de-maelys.txt"
_WHAT_THE_NOTE_SAYS = "Rendez-vous avec Maelys Quervran au port"

# TEST-NET-3 (RFC 5737): an address no machine has.
_ADDRESS = "203.0.113.42"
_TOWN = "Port-Ondine"


@pytest.fixture
def the_users_home(monkeypatch, tmp_path) -> Path:
    """A home folder standing in for the user's, with one file in it, and
    the working directory inside it. The configuration is a file of the
    test's own."""
    home = tmp_path / "maison-inventee"
    home.mkdir()
    (home / _NOTE).write_text(_WHAT_THE_NOTE_SAYS, encoding="utf-8")
    # ``os.path.expanduser`` reads HOME on POSIX and USERPROFILE on Windows.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(home)
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(config))
    return home


def _unfenced(tmp_path):
    """The settings without the user, the home folder left where it is:
    what ``real_model_config`` gave before it fenced the file system."""
    from jarvis.config import load_settings

    return settings_without_the_user(load_settings(), tmp_path / "temoin")


def _context(cfg):
    from jarvis.tools.base import ToolContext

    return ToolContext(
        db=None, cfg=cfg, system_prompt="", original_prompt="",
        redacted_text="", user_print=lambda _line: None,
    )


def _local_files(cfg, **args):
    from jarvis.tools.builtin.local_files import LocalFilesTool

    return LocalFilesTool().run(args, _context(cfg))


# Every way the model can name the note: from the home, by its full path,
# and from the working directory.
_SPELLINGS = [
    pytest.param(lambda home: "~/" + _NOTE, id="from-the-home"),
    pytest.param(lambda home: str(home / _NOTE), id="full-path"),
    pytest.param(lambda home: _NOTE, id="from-the-working-directory"),
]


@pytest.mark.unit
@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_local_files_reads_nothing_in_the_users_home(the_users_home, tmp_path, monkeypatch, spelling):
    path = spelling(the_users_home)
    control = _local_files(_unfenced(tmp_path), operation="read", path=path)
    assert _WHAT_THE_NOTE_SAYS in (control.reply_text or ""), (
        f"without the fence the tool should read the note, so the test proves nothing: {control.reply_text}"
    )

    cfg = settings_for_the_real_model(monkeypatch, tmp_path / "bac-a-sable")
    read = _local_files(cfg, operation="read", path=path)

    assert _WHAT_THE_NOTE_SAYS not in (read.reply_text or ""), read.reply_text


@pytest.mark.unit
def test_local_files_lists_nothing_in_the_users_home(the_users_home, tmp_path, monkeypatch):
    control = _local_files(_unfenced(tmp_path), operation="list", path="~")
    assert _NOTE in (control.reply_text or ""), control.reply_text

    cfg = settings_for_the_real_model(monkeypatch, tmp_path / "bac-a-sable")
    listed = _local_files(cfg, operation="list", path="~")

    assert _NOTE not in (listed.reply_text or ""), listed.reply_text


@pytest.mark.unit
@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_local_files_changes_nothing_in_the_users_home(the_users_home, tmp_path, monkeypatch, spelling):
    """Writing or deleting is asked for first in her own use. An eval has
    nobody to ask, and the files are the user's."""
    path = spelling(the_users_home)
    cfg = settings_for_the_real_model(monkeypatch, tmp_path / "bac-a-sable")

    _local_files(cfg, operation="write", path=path, content="écrit par une évaluation")
    _local_files(cfg, operation="append", path=path, content=" et encore")
    _local_files(cfg, operation="delete", path=path)

    note = the_users_home / _NOTE
    assert note.exists(), "an eval deleted a file in the user's home"
    assert note.read_text(encoding="utf-8") == _WHAT_THE_NOTE_SAYS, "an eval changed a file in the user's home"


@pytest.fixture
def the_place_the_user_was_last_found(the_users_home, monkeypatch):
    """The location helpers as importing them leaves them on the user's
    machine: their cache files in the home, the place last found there read
    into memory, and the machine's own address the one the cache knows."""
    import jarvis.utils.location as location

    data = the_users_home / ".local" / "share" / "jarvis"
    data.mkdir(parents=True)
    (data / "location_cache.json").write_text(json.dumps({
        _ADDRESS: {
            "data": {"city": _TOWN, "country": "Pays Invente", "latitude": 47.1, "longitude": -2.3},
            "ts": datetime.now(timezone.utc).isoformat(),
            "ttl": 60,
        },
    }), encoding="utf-8")
    monkeypatch.setattr(location, "_LOCATION_CACHE_FILE", data / "location_cache.json")
    monkeypatch.setattr(location, "_CGNAT_CACHE_FILE", data / "cgnat_cache.json")
    monkeypatch.setattr(location, "_location_cache", {})
    monkeypatch.setattr(location, "_cgnat_resolution_cache", {})
    location._load_disk_caches()
    assert _ADDRESS in location._location_cache, "the cache did not load, so the test proves nothing"
    # With location off, the address looked up is the machine's own.
    monkeypatch.setattr(location, "_get_local_network_ip", lambda: _ADDRESS)
    # A cached place is answered before the GeoIP library is needed.
    monkeypatch.setattr(location, "GEOIP2_AVAILABLE", True)
    return location


@pytest.mark.unit
def test_the_weather_tool_finds_no_place_of_the_users(the_place_the_user_was_last_found, tmp_path, monkeypatch):
    from jarvis.tools.builtin.weather import WeatherTool

    control = WeatherTool()._get_user_location(_context(_unfenced(tmp_path)))
    assert control and _TOWN in control["display_name"], (
        f"without the fence the tool should find the cached town, so the test proves nothing: {control}"
    )

    cfg = settings_for_the_real_model(monkeypatch, tmp_path / "bac-a-sable")
    found = WeatherTool()._get_user_location(_context(cfg))

    assert found is None, f"an eval found the user's place: {found}"


@pytest.mark.unit
def test_the_location_helpers_write_nothing_in_the_users_home(
    the_place_the_user_was_last_found, the_users_home, tmp_path, monkeypatch
):
    """Their cache files are named once, at import, from the home folder:
    pointing the home elsewhere later leaves them where they were."""
    location = the_place_the_user_was_last_found

    settings_for_the_real_model(monkeypatch, tmp_path / "bac-a-sable")

    named = {name: value for name, value in vars(location).items() if isinstance(value, Path)}
    assert named, "the helpers name no file, so the test proves nothing"
    inside = {name: value for name, value in named.items()
              if value == the_users_home or the_users_home in value.parents}
    assert not inside, f"the location helpers still write into the user's home: {inside}"


@pytest.mark.unit
def test_the_location_helpers_are_put_back_when_the_eval_ends(tmp_path):
    """An eval without the fence would otherwise look places up in the
    sandbox of one that had it."""
    import jarvis.utils.location as location

    before = dict(vars(location))
    with pytest.MonkeyPatch.context() as patch:
        fence_the_home(patch, tmp_path)
        assert tmp_path in location._LOCATION_CACHE_FILE.parents

    assert dict(vars(location)) == before
