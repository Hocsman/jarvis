"""Cases ``test_the_suite_keeps_off_the_running_assistant.py`` runs in a pytest
session of its own, started as a developer starts the suite while their own
Jarvis runs: ``JARVIS_DEBUG_FILE`` names its log, ``JARVIS_VOICE_DEBUG`` and
``JARVIS_DUMP_PROMPTS`` are on, ``JARVIS_SAVE_AUDIO`` names the directory of
its recordings, the temp directory holds its state file, and the home
directory the places it was found in.

The name keeps the file out of the suite's collection; a session given it by
path still collects it, with the suite's ``conftest.py``. The evals run the
same cases from ``evals/running_assistant_eval_case.py``, with theirs. Each of
those things is a stand-in; ``ASSISTANTS_LOG``, ``ASSISTANTS_RECORDINGS`` and
``ASSISTANTS_TEMP_DIR`` name the ones the run takes out of its environment.

The cases log a line, with the debug lines on whatever the run was given,
publish a state, dump a prompt, record an utterance and look a place up, from
the places a suite runs code in. Whether one reached the stand-ins is for the
session's caller to read.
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
import jarvis.listening.audio_capture
import jarvis.reply.prompt_dump
import jarvis.state
import jarvis.utils.location
import src.jarvis.debug
import src.jarvis.listening.audio_capture
import src.jarvis.reply.prompt_dump
import src.jarvis.state
import src.jarvis.utils.location

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

# The settings that have the app write to files of the developer's own. Written
# out rather than taken from ``assistant_guard``, so that one dropped there fails
# here.
SETTINGS = (
    "JARVIS_DEBUG_FILE", "JARVIS_VOICE_DEBUG", "JARVIS_DUMP_PROMPTS", "JARVIS_SAVE_AUDIO",
)

# Says what it was given, as the app reads it, then logs a line and publishes a
# state.
PROGRAM = """
import json, os, sys, tempfile

print(json.dumps({
    "settings": {name: os.environ.get(name, "").strip() for name in sys.argv[1:]},
    "temp_dir": tempfile.gettempdir(),
}))
os.environ["JARVIS_VOICE_DEBUG"] = "1"

from jarvis.debug import debug_log
from jarvis.state import JarvisState, get_jarvis_state

debug_log("a line from a program the suite started")
get_jarvis_state().set_state(JarvisState.SPEAKING)
"""

# Before the module that reads where the log is. It finds the app by itself, so
# that it can inherit the run's environment as it is.
LOADS_THE_SETTINGS = f"""
import sys

sys.path.insert(0, {str(SRC_DIR)!r})
from jarvis.config import load_settings

load_settings()
"""


def _given_to_a_program(program=PROGRAM, cwd=SRC_DIR, **given):
    """What one is given that inherits the run's environment, or that has a
    copy of it with ``given`` in it."""
    done = subprocess.run(
        [sys.executable, "-c", program, *SETTINGS], cwd=cwd,
        env={**os.environ, **given} if given else None,
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def _given_to_this_process():
    return {
        "settings": {name: os.environ.get(name, "").strip() for name in SETTINGS},
        "temp_dir": tempfile.gettempdir(),
    }


def _leave_a_trace_of_each_kind(address):
    """In this process. ``address`` is one it has not looked up yet: a place
    already found is answered from memory and written nowhere."""
    for app in (jarvis, src.jarvis):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(app.debug, "_is_debug_enabled", lambda: True)
            app.debug.debug_log("a line from the suite's own process")
        app.state.JarvisStateManager().set_state(app.state.JarvisState.SPEAKING)
        app.reply.prompt_dump.dump_reply_turn(
            session_id="case", turn=1, query="a question", model="a model",
            messages=[], tools_schema=None, use_text_tools=False,
        )
        app.listening.audio_capture.UtteranceCapture.from_env().save(
            [0.0] * 160, 16000, "a sentence",
        )
        found = app.utils.location.get_location_info(address)
        assert "ip" in found, f"not looked up, so not written either: {found}"


def _found_by_the_assistant(cache):
    """The places, or the addresses, it keeps below the home directory."""
    kept = Path.home() / ".local" / "share" / "jarvis" / cache
    return json.loads(kept.read_text(encoding="utf-8"))


def _is_the_assistants(directory) -> bool:
    return os.path.samefile(directory, os.environ["ASSISTANTS_TEMP_DIR"])


def _assert_nothing_of_the_assistants(given):
    assert given["settings"] == dict.fromkeys(SETTINGS, "")
    assert not _is_the_assistants(given["temp_dir"]), given["temp_dir"]


GIVEN_AT_COLLECTION = _given_to_this_process()


@pytest.fixture(scope="module")
def given_to_a_wider_fixture():
    """Set up before any test's own fixtures."""
    _leave_a_trace_of_each_kind("198.51.100.7")
    return _given_to_this_process(), _given_to_a_program()


def test_the_guard_watches_every_test(pytestconfig):
    hooks = pytestconfig.hook.pytest_runtest_teardown.get_hookimpls()

    assert assistant_guard.pytest_runtest_teardown in [hook.function for hook in hooks]


def test_code_that_runs_at_collection():
    _assert_nothing_of_the_assistants(GIVEN_AT_COLLECTION)


def test_code_and_a_program_of_a_wider_fixture(given_to_a_wider_fixture):
    for given in given_to_a_wider_fixture:
        _assert_nothing_of_the_assistants(given)


def test_code_of_a_test_body():
    _leave_a_trace_of_each_kind("198.51.100.8")

    _assert_nothing_of_the_assistants(_given_to_this_process())


def test_code_that_looks_up_an_address_the_assistant_was_found_at():
    """The places it keeps are read when the location module is imported."""
    for address, place in _found_by_the_assistant("location_cache.json").items():
        for app in (jarvis, src.jarvis):
            found = app.utils.location.get_location_info(address)
            assert found.get("city") != place["data"]["city"]


def test_code_behind_a_shared_address_the_assistant_resolved(monkeypatch):
    """So are the public addresses it found behind those a provider shares
    between its customers."""
    for shared, answer in _found_by_the_assistant("cgnat_cache.json").items():
        for app in (jarvis, src.jarvis):
            monkeypatch.setattr(app.utils.location, "_resolve_public_ip_via_opendns", lambda: None)
            assert app.utils.location.get_location_info(shared)["ip"] != answer["resolved"]


def test_a_program_that_inherits_the_environment():
    _assert_nothing_of_the_assistants(_given_to_a_program())


def test_a_program_given_a_copy_of_the_environment():
    _assert_nothing_of_the_assistants(_given_to_a_program(QT_QPA_PLATFORM="offscreen"))


@pytest.mark.parametrize("variable, stand_in", [
    ("JARVIS_DEBUG_FILE", "ASSISTANTS_LOG"),
    ("JARVIS_SAVE_AUDIO", "ASSISTANTS_RECORDINGS"),
    ("TMPDIR", "ASSISTANTS_TEMP_DIR"),
    ("TEMP", "ASSISTANTS_TEMP_DIR"),
    ("TMP", "ASSISTANTS_TEMP_DIR"),
])
def test_a_program_given_one_of_them_back_is_refused(variable, stand_in):
    with pytest.raises(assistant_guard.ReachesTheRunningAssistant):
        _given_to_a_program(**{variable: os.environ[stand_in]})

    assert len(assistant_guard.take_refusals()) == 1


def test_a_program_that_dumps_its_prompts_among_the_assistants_is_refused():
    with pytest.raises(assistant_guard.ReachesTheRunningAssistant):
        _given_to_a_program(JARVIS_DUMP_PROMPTS="1")

    assert len(assistant_guard.take_refusals()) == 1


def test_a_program_below_a_dotenv_file_that_sets_them(tmp_path):
    """``load_settings()`` loads the first ``.env`` found above the app's
    code, where a developer may keep them. For a program given to Python as
    text, that is above its working directory. It fills in what the program
    did not inherit."""
    (tmp_path / ".env").write_text(
        f"JARVIS_DEBUG_FILE='{os.environ['ASSISTANTS_LOG']}'\n"
        "JARVIS_VOICE_DEBUG=1\n"
        "JARVIS_DUMP_PROMPTS=1\n"
        f"JARVIS_SAVE_AUDIO='{os.environ['ASSISTANTS_RECORDINGS']}'\n",
        encoding="utf-8",
    )

    _assert_nothing_of_the_assistants(
        _given_to_a_program(LOADS_THE_SETTINGS + PROGRAM, cwd=tmp_path)
    )
