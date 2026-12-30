"""The suite keeps off the assistant running beside it.

A developer runs the suite on the machine their own Jarvis runs on, and two of
its files are within reach of every test. Its log is the file
``JARVIS_DEBUG_FILE`` names, and a suite given that variable, and
``JARVIS_VOICE_DEBUG``, appends its own lines there. Its state is a file in
the system temp directory, which its orb and its face show: a test, or a
program a test starts, that publishes a state there changes what they show.

``conftest.py`` blanks both variables and gives the run a temp directory of its
own, before collection, so that nothing the suite runs is given the
assistant's: not a test's body, not a wider fixture, not a program either
starts. The guard in ``assistant_guard.py`` refuses a program whose environment
leads it to the assistant all the same, and fails the test that started it.
These tests hold both to that, and never put the developer's own files at
stake: each uses stand-ins in a directory of its own.

The assistant's crash files and its lock are within reach of the desktop app's
own tests alone. ``test_desktop_app.py`` gives each of them a home of its own,
and holds itself to that.
"""

from __future__ import annotations

import asyncio
import ctypes.util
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


def test_the_guard_is_armed_for_every_test_in_this_suite(pytestconfig):
    hooks = pytestconfig.hook.pytest_runtest_teardown.get_hookimpls()

    assert assistant_guard.pytest_runtest_teardown in [hook.function for hook in hooks]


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

    def assert_refused(self, directory, reached, **given):
        """The program inherits the run's environment, or is given a copy of
        it with ``given`` in it."""
        env = {**os.environ, **given} if given else None
        with pytest.raises(assistant_guard.ReachesTheRunningAssistant, match=reached):
            subprocess.run(self.PROGRAM, cwd=directory, env=env, timeout=60)

        assert len(assistant_guard.take_refusals()) == 1
        assert not (directory / "started").exists()

    def test_a_program_given_the_log_is_refused(self, log, tmp_path):
        self.assert_refused(tmp_path, "its log", JARVIS_DEBUG_FILE=str(log))

    def test_the_same_log_spelt_another_way_is_refused(self, log, tmp_path):
        detour = log.parent / ".." / log.parent.name / log.name

        self.assert_refused(tmp_path, "its log", JARVIS_DEBUG_FILE=str(detour))

    @pytest.mark.parametrize("variable", assistant_guard.TEMP_DIR_VARIABLES)
    def test_a_program_given_the_temp_directory_is_refused(self, temp_dir, tmp_path, variable):
        self.assert_refused(tmp_path, "its temp directory", **{variable: str(temp_dir)})

    def test_a_program_that_inherits_the_temp_directory_is_refused(
        self, temp_dir, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TEMP", str(temp_dir))

        self.assert_refused(tmp_path, "its temp directory")

    def test_a_program_left_to_find_a_temp_directory_by_itself_is_refused(
        self, tmp_path, monkeypatch
    ):
        for name in assistant_guard.TEMP_DIR_VARIABLES:
            monkeypatch.delenv(name)

        self.assert_refused(tmp_path, "its temp directory")

    def test_a_program_given_a_temp_directory_that_does_not_exist_is_refused(self, tmp_path):
        """Python then finds the system's by itself."""
        missing = str(tmp_path / "missing")

        self.assert_refused(
            tmp_path, "its temp directory",
            **dict.fromkeys(assistant_guard.TEMP_DIR_VARIABLES, missing),
        )

    def test_it_is_refused_whatever_its_name(self):
        """A launcher or a script runs Python under a name of its own."""
        for executable in (None, "C:\\Windows\\py.exe", "/opt/bin/jarvis"):
            assert assistant_guard.reached_by(executable, {"PATH": "/opt/bin"}), executable

    def test_the_program_ctypes_finds_a_library_with_is_let_through(self):
        """On Linux ``find_library``, and so ``import sounddevice``, runs
        ``ldconfig`` with an environment written out from nothing."""
        ctypes.util.find_library("c")

        assert assistant_guard.reached_by("/sbin/ldconfig", {"LC_ALL": "C", "LANG": "C"}) == []

    def test_a_program_started_through_asyncio_is_refused(self, temp_dir, tmp_path, monkeypatch):
        """As the app starts an MCP server."""
        monkeypatch.setenv("TEMP", str(temp_dir))

        async def start():
            await asyncio.create_subprocess_exec(*self.PROGRAM, cwd=tmp_path)

        with pytest.raises(assistant_guard.ReachesTheRunningAssistant):
            asyncio.run(start())

        assert len(assistant_guard.take_refusals()) == 1

    def test_an_environment_of_bytes_is_read_as_well(self, log, temp_dir):
        """POSIX takes one."""
        given = {"JARVIS_DEBUG_FILE": log, "TMPDIR": temp_dir}
        in_bytes = {os.fsencode(name): os.fsencode(value) for name, value in given.items()}

        assert len(assistant_guard.reached_by(b"/usr/bin/python3", in_bytes)) == 2

    def test_what_it_protects_is_taken_once(self, log, tmp_path, monkeypatch):
        """A second session in the same process starts in the environment the
        first one made its own."""
        monkeypatch.setenv("JARVIS_DEBUG_FILE", str(tmp_path / "own.log"))

        assistant_guard.arm()

        subprocess.run(self.PROGRAM, cwd=tmp_path, check=True, timeout=60)
        assert (tmp_path / "started").exists()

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
from assistant_guard import pytest_runtest_teardown  # noqa: F401


def pytest_configure():
    assistant_guard.arm()
"""

INNER_TESTS = """
import os
import subprocess
import sys

import pytest


def start(**given):
    subprocess.run([sys.executable, "-c", ""], env={**os.environ, **given}, timeout=60)


def start_and_swallow():
    try:
        start()
    except Exception:
        pass


@pytest.fixture(scope="module")
def swallows_a_refusal():
    start_and_swallow()


@pytest.fixture(scope="module")
def lets_a_refusal_out():
    start()


@pytest.fixture(scope="class")
def swallows_a_refusal_at_the_end():
    yield
    start_and_swallow()


def test_a_program_whose_refusal_the_caller_swallows():
    start_and_swallow()


def test_a_program_a_wider_fixture_starts(swallows_a_refusal):
    pass


def test_a_program_whose_refusal_a_wider_fixture_lets_out(lets_a_refusal_out):
    pass


def test_after_a_wider_fixture_that_could_not_be_set_up():
    pass


class TestAFixtureThatEndsWithTheClass:
    def test_a_program_a_wider_fixture_starts_at_its_end(self, swallows_a_refusal_at_the_end):
        pass


def test_after_a_wider_fixture_that_started_one_at_its_end():
    pass


@pytest.fixture
def fails_at_the_end():
    yield
    raise RuntimeError("a fault of its own")


def test_a_program_in_a_test_whose_end_fails_by_itself(fails_at_the_end):
    start_and_swallow()


def test_after_one_whose_end_failed_by_itself():
    pass


def test_a_program_given_something_private():
    # First by name: pytest shows the first few variables of an environment.
    start(AAA_KEY="-".join(["the", "developers", "own"]))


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

    @pytest.mark.parametrize("name", [
        "test_a_program_whose_refusal_the_caller_swallows",
        "test_a_program_a_wider_fixture_starts",
        "test_a_program_whose_refusal_a_wider_fixture_lets_out",
        "test_a_program_a_wider_fixture_starts_at_its_end",
        "test_a_program_in_a_test_whose_end_fails_by_itself",
    ])
    def test_a_refusal_fails_the_test_it_was_met_in(self, inner, name):
        assert "would reach its temp directory" in inner[name], inner[name]

    @pytest.mark.parametrize("name", [
        "test_after_a_wider_fixture_that_could_not_be_set_up",
        "test_after_a_wider_fixture_that_started_one_at_its_end",
        "test_after_one_whose_end_failed_by_itself",
        "test_a_program_given_a_temp_directory_of_its_own",
    ])
    def test_and_no_other(self, inner, name):
        assert inner[name] == "", inner[name]

    def test_nothing_of_the_programs_environment_is_shown(self, inner):
        """It is a copy of the developer's own, more often than not."""
        shown = inner["test_a_program_given_something_private"]

        assert "would reach its temp directory" in shown, shown
        assert "the-developers-own" not in shown, shown
