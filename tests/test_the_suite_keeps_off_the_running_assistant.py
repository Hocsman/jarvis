"""The suite keeps off the assistant running beside it.

A developer runs the suite on the machine their own Jarvis runs on, and some
of its files are within a test's reach. Its log is the file
``JARVIS_DEBUG_FILE`` names, and a suite started with that variable, and with
``JARVIS_VOICE_DEBUG``, appends its own lines there. Its state is a file in
the system temp directory, which its orb and its face show: a test, or a
program a test starts, that publishes a state changes what they show. Its
crash files are in the user's own log directory: a test of the crash
detection writes them and clears them away.

``conftest.py`` takes both variables out of the run's environment and gives
the run a temp directory of its own, before collection, so that everything the
suite runs gets neither: a test's body, wider fixtures and the programs either
starts. The guard in ``assistant_guard.py`` refuses a program whose
environment leads it to the assistant all the same, and fails the test that
started it. The tests of the crash detection have a home of their own. These
tests hold all three to that, and never put the developer's own files at
stake: each uses stand-ins in a directory of its own.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import assistant_guard
import inner_session

TESTS_DIR = Path(__file__).resolve().parent
CASE = TESTS_DIR / "running_assistant_case.py"


def run_a_session(*tests, **environment):
    """A session under the suite's own ``conftest.py``, given its tests by path."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *map(str, tests)],
        cwd=TESTS_DIR.parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **environment},
        capture_output=True, text=True, timeout=300,
    )


def test_the_guard_is_armed_for_every_test_in_this_suite(request):
    assert "_no_program_reaches_the_running_assistant" in request.fixturenames


class TestASuiteStartedBesideIt:
    """A session started with a stand-in for the assistant's log and one for
    its temp directory."""

    LOG = "a line of the assistant's own\n"
    STATE = "idle"

    @pytest.fixture(scope="class")
    def log(self, tmp_path_factory):
        log = tmp_path_factory.mktemp("assistant") / "jarvis.log"
        log.write_text(self.LOG, encoding="utf-8")
        return log

    @pytest.fixture(scope="class")
    def temp_dir(self, tmp_path_factory):
        temp_dir = tmp_path_factory.mktemp("temp")
        (temp_dir / "jarvis_state").write_text(self.STATE, encoding="utf-8")
        return temp_dir

    @pytest.fixture(scope="class")
    def session(self, log, temp_dir):
        return run_a_session(
            CASE,
            JARVIS_DEBUG_FILE=str(log), JARVIS_VOICE_DEBUG="1",
            TMPDIR=str(temp_dir), TEMP=str(temp_dir), TMP=str(temp_dir),
            ASSISTANTS_LOG=str(log), ASSISTANTS_TEMP_DIR=str(temp_dir),
        )

    def test_nothing_it_runs_is_given_the_log_the_debug_switch_or_the_temp_directory(
        self, session
    ):
        assert session.returncode == 0, session.stdout[-6000:] + session.stderr[-2000:]

    def test_the_log_is_as_it_was(self, session, log):
        assert log.read_text(encoding="utf-8") == self.LOG

    def test_the_state_the_orb_and_the_face_show_is_as_it_was(self, session, temp_dir):
        assert (temp_dir / "jarvis_state").read_text(encoding="utf-8") == self.STATE

    def test_the_temp_directory_keeps_only_what_pytest_keeps_of_its_last_runs(
        self, session, temp_dir
    ):
        left = sorted(path.name for path in temp_dir.iterdir() if path.name != "jarvis_state")

        assert len(left) == 1 and left[0].startswith("pytest-of-"), left


def test_the_desktop_apps_tests_leave_its_crash_files_and_its_lock_as_they_were(
    tmp_path, monkeypatch
):
    from desktop_app.app import get_crash_paths, get_lock_file_path

    home = dict.fromkeys(("HOME", "USERPROFILE", "LOCALAPPDATA"), str(tmp_path))
    with monkeypatch.context() as patch:
        for name, value in home.items():
            patch.setenv(name, value)
        files = [*get_crash_paths(), get_lock_file_path()]
    for file in files:
        file.write_text("the assistant's own", encoding="utf-8")

    session = run_a_session(TESTS_DIR / "test_desktop_app.py", **home)

    assert session.returncode == 0, session.stdout[-6000:] + session.stderr[-2000:]
    left = {file.name: file.read_text(encoding="utf-8") for file in files if file.exists()}
    assert left == {file.name: "the assistant's own" for file in files}


class TestTheGuard:
    """The guard against stand-ins for the assistant's log and temp
    directory. The program started here leaves a file behind, so one that is
    refused is seen never to have started."""

    PROGRAM = [sys.executable, "-c", "open('started', 'w').close()"]

    @pytest.fixture
    def log(self, tmp_path, monkeypatch):
        log = tmp_path / "assistant" / "jarvis.log"
        log.parent.mkdir()
        monkeypatch.setattr(assistant_guard, "_logs", frozenset({assistant_guard.key(log)}))
        return log

    @pytest.fixture
    def temp_dir(self, tmp_path, monkeypatch):
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()
        monkeypatch.setattr(
            assistant_guard, "_temp_dirs", frozenset({assistant_guard.key(temp_dir)})
        )
        return temp_dir

    def assert_refused(self, directory, env, reached):
        with pytest.raises(assistant_guard.ReachesTheRunningAssistant, match=reached):
            subprocess.run(self.PROGRAM, cwd=directory, env=env, timeout=60)

        assert len(assistant_guard.take_refusals()) == 1
        assert not (directory / "started").exists()

    def test_a_program_given_the_log_is_refused(self, log, tmp_path):
        env = {**os.environ, "JARVIS_DEBUG_FILE": str(log)}

        self.assert_refused(tmp_path, env, "its log")

    def test_the_same_log_spelt_another_way_is_refused(self, log, tmp_path):
        detour = log.parent / ".." / log.parent.name / log.name

        self.assert_refused(tmp_path, {**os.environ, "JARVIS_DEBUG_FILE": str(detour)}, "its log")

    @pytest.mark.parametrize("variable", assistant_guard.TEMP_DIR_VARIABLES)
    def test_a_program_given_the_temp_directory_is_refused(self, temp_dir, tmp_path, variable):
        self.assert_refused(
            tmp_path, {**os.environ, variable: str(temp_dir)}, "its temp directory"
        )

    def test_a_program_that_inherits_the_temp_directory_is_refused(
        self, temp_dir, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TEMP", str(temp_dir))

        self.assert_refused(tmp_path, None, "its temp directory")

    def test_a_program_left_to_find_a_temp_directory_by_itself_is_refused(self, tmp_path):
        env = {
            name: value for name, value in os.environ.items()
            if name not in assistant_guard.TEMP_DIR_VARIABLES
        }

        self.assert_refused(tmp_path, env, "its temp directory")

    def test_the_program_ctypes_finds_a_library_with_is_let_through(self):
        """On Linux ``find_library``, and so ``import sounddevice``, runs
        ``ldconfig`` with an environment written out from nothing. It runs none
        of the app's code, so it has no state to publish. This is the event it
        raises, on every system."""
        command = ["/sbin/ldconfig", "-p"]

        sys.audit("subprocess.Popen", command[0], command, None, {"LC_ALL": "C", "LANG": "C"})

        assert assistant_guard.take_refusals() == []

    def test_a_program_given_a_log_and_a_temp_directory_of_its_own_starts(
        self, log, temp_dir, tmp_path
    ):
        env = {
            **os.environ,
            "JARVIS_DEBUG_FILE": str(tmp_path / "own.log"),
            **dict.fromkeys(assistant_guard.TEMP_DIR_VARIABLES, str(tmp_path)),
        }

        subprocess.run(self.PROGRAM, cwd=tmp_path, env=env, check=True, timeout=60)

        assert (tmp_path / "started").exists()
        assert assistant_guard.take_refusals() == []


# The session keeps the temp directory it was started with, the assistant's as
# far as the guard knows, so a program that inherits it is refused.
INNER_CONFTEST = """
import assistant_guard
from assistant_guard import _no_program_reaches_the_running_assistant  # noqa: F401


def pytest_configure():
    assistant_guard.arm()
"""

INNER_TESTS = """
import os
import subprocess
import sys

import pytest


def start(**environment):
    try:
        subprocess.run([sys.executable, "-c", ""], env={**os.environ, **environment}, timeout=60)
    except Exception:
        pass


@pytest.fixture(scope="module")
def started_by_a_wider_fixture():
    start()


def test_a_program_whose_refusal_the_caller_swallows():
    start()


def test_a_program_a_wider_fixture_starts(started_by_a_wider_fixture):
    pass


def test_a_program_given_a_temp_directory_of_its_own(tmp_path):
    start(TMPDIR=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
"""


class TestTheGuardEndToEnd:
    """An inner session with the guard and no directory of its own."""

    @pytest.fixture(scope="class")
    def inner(self, tmp_path_factory):
        return inner_session.run(
            tmp_path_factory.mktemp("inner_session"), conftest=INNER_CONFTEST, tests=INNER_TESTS
        )

    def test_a_refusal_the_caller_swallows_still_fails_the_test(self, inner):
        outcome = inner["test_a_program_whose_refusal_the_caller_swallows"]

        assert "would reach the running assistant" in outcome, outcome

    def test_a_refusal_a_wider_fixture_swallows_fails_the_test_it_was_set_up_for(self, inner):
        outcome = inner["test_a_program_a_wider_fixture_starts"]

        assert "would reach the running assistant" in outcome, outcome

    def test_a_program_given_a_temp_directory_of_its_own_passes(self, inner):
        outcome = inner["test_a_program_given_a_temp_directory_of_its_own"]

        assert outcome == "", outcome
