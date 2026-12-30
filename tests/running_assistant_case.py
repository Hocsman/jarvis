"""Cases ``test_the_suite_keeps_off_the_running_assistant.py`` runs in a pytest
session of its own, started as a developer starts the suite while their own
Jarvis runs: ``JARVIS_DEBUG_FILE`` names its log, ``JARVIS_VOICE_DEBUG`` is on
and the temp directory holds its state file.

The name keeps the file out of the suite's collection; a session given it by
path still collects it, with the suite's ``conftest.py``. ``ASSISTANTS_LOG``
and ``ASSISTANTS_TEMP_DIR`` name the stand-ins the session was started with.

The cases log a line, with the debug lines on whatever the run was given, and
publish a state, from each place the suite runs code in. Whether one reached
the stand-ins is for the session's caller to read.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import assistant_guard

# At collection, as the suite's modules import them, and under both names the
# suite uses, which are distinct modules.
import jarvis.debug
import jarvis.state
import src.jarvis.debug
import src.jarvis.state

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

# Says what it was given, as the app reads it, then logs a line and publishes a
# state.
PROGRAM = """
import json, os, tempfile

print(json.dumps({
    "log": os.environ.get("JARVIS_DEBUG_FILE", "").strip(),
    "debug_lines": os.environ.get("JARVIS_VOICE_DEBUG") == "1",
    "temp_dir": tempfile.gettempdir(),
}))
os.environ["JARVIS_VOICE_DEBUG"] = "1"

from jarvis.debug import debug_log
from jarvis.state import JarvisState, get_jarvis_state

debug_log("a line from a program the suite started")
get_jarvis_state().set_state(JarvisState.SPEAKING)
"""

# Loads the settings before the module that reads where the log is.
PROGRAM_THAT_LOADS_THE_SETTINGS_FIRST = """
from jarvis.config import load_settings

load_settings()

from jarvis.debug import debug_log

debug_log("a line from a program the suite started below a .env")
"""


def _run_a_program(**given):
    """One that inherits the run's environment, or is given a copy of it with
    ``given`` in it."""
    done = subprocess.run(
        [sys.executable, "-c", PROGRAM], cwd=SRC_DIR,
        env={**os.environ, **given} if given else None,
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def _log_and_publish():
    for debug, state in (
        (jarvis.debug, jarvis.state),
        (src.jarvis.debug, src.jarvis.state),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(debug, "_is_debug_enabled", lambda: True)
            debug.debug_log("a line from the suite's own process")
        state.JarvisStateManager().set_state(state.JarvisState.SPEAKING)


def _is_the_assistants(directory) -> bool:
    return os.path.samefile(directory, os.environ["ASSISTANTS_TEMP_DIR"])


def _assert_it_was_given_nothing_of_the_assistants(seen):
    assert (seen["log"], seen["debug_lines"]) == ("", False)
    assert not _is_the_assistants(seen["temp_dir"]), seen["temp_dir"]


@pytest.fixture(scope="module")
def seen_from_a_wider_fixture():
    """Set up before any test's own fixtures."""
    _log_and_publish()
    return _run_a_program()


def test_code_and_a_program_of_a_wider_fixture(seen_from_a_wider_fixture):
    _assert_it_was_given_nothing_of_the_assistants(seen_from_a_wider_fixture)


def test_code_of_a_test_body():
    _log_and_publish()

    assert not _is_the_assistants(tempfile.gettempdir()), tempfile.gettempdir()


def test_a_program_that_inherits_the_environment():
    _assert_it_was_given_nothing_of_the_assistants(_run_a_program())


def test_a_program_given_a_copy_of_the_environment():
    _assert_it_was_given_nothing_of_the_assistants(_run_a_program(QT_QPA_PLATFORM="offscreen"))


@pytest.mark.parametrize("variable, stand_in", [
    ("JARVIS_DEBUG_FILE", "ASSISTANTS_LOG"),
    ("TMPDIR", "ASSISTANTS_TEMP_DIR"),
    ("TEMP", "ASSISTANTS_TEMP_DIR"),
    ("TMP", "ASSISTANTS_TEMP_DIR"),
])
def test_a_program_given_one_of_them_back_is_refused(variable, stand_in):
    with pytest.raises(assistant_guard.ReachesTheRunningAssistant):
        _run_a_program(**{variable: os.environ[stand_in]})

    assert len(assistant_guard.take_refusals()) == 1


def test_a_program_below_a_dotenv_file_that_names_the_log(tmp_path, monkeypatch):
    """``load_settings()`` loads the first ``.env`` found above the app's
    code, where a developer may keep both variables. For a program given to
    Python as text, that is above its working directory."""
    (tmp_path / ".env").write_text(
        f"JARVIS_DEBUG_FILE='{os.environ['ASSISTANTS_LOG']}'\nJARVIS_VOICE_DEBUG=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(SRC_DIR))

    subprocess.run(
        [sys.executable, "-c", PROGRAM_THAT_LOADS_THE_SETTINGS_FIRST],
        cwd=tmp_path, check=True, timeout=120,
    )
