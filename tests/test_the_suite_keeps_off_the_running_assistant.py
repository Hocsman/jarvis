"""The tests and the evals keep off the assistant running beside them.

A developer runs both on the machine their own Jarvis runs on, where some of
its files are within reach of what they run:

* its log, the file ``JARVIS_DEBUG_FILE`` names: a run given that variable, and
  ``JARVIS_VOICE_DEBUG``, appends its own lines there;
* its state, a file in the system temp directory which its orb and its face
  show: a state published there changes what they show;
* its prompts, which ``JARVIS_DUMP_PROMPTS`` has it keep below the home
  directory, and its recordings, in the directory ``JARVIS_SAVE_AUDIO`` names:
  a run given either adds its own;
* the places it was found in, below the home directory too: the location module
  reads them when it is imported and writes them after a lookup.

``assistant_guard.py`` blanks the four variables and gives the run a temp
directory of its own, before anything imports the app, so that nothing a run
does is given the assistant's: not a test's body, not a wider fixture, not a
program either starts. The places are the exception, kept from the run's own
process alone. It then refuses a program whose environment leads it to the
assistant all the same, and fails the test that started it. These tests hold it
to that in both suites, and never put the developer's own files at stake: each
uses stand-ins in a directory of its own.

The assistant's crash files and its lock are within reach of the desktop app's
own tests alone. ``test_desktop_app.py`` gives each of them a home of its own,
and holds itself to that.
"""

from __future__ import annotations

import asyncio
import ctypes.util
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import assistant_guard
import inner_session

TESTS_DIR = Path(__file__).resolve().parent
CASE = TESTS_DIR / "running_assistant_case.py"
EVALS_CASE = TESTS_DIR.parent / "evals" / "running_assistant_eval_case.py"

# The evals' report, asked for in the system temp directory as the launchers do.
REPORT = "report.md"


def run_a_session(*tests, **environment):
    """A session given its tests by path, under the ``conftest.py`` beside them."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *map(str, tests)],
        cwd=TESTS_DIR.parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **environment},
        capture_output=True, text=True, timeout=300,
    )


class StartedBesideIt:
    """A session of one suite, started with every diagnostic on and a stand-in
    for each thing of the assistant's: its log, its recordings, its temp
    directory, and the home directory that holds its prompts and the places it
    was found in."""

    CASE: Path
    LOG = "a line of the assistant's own\n"
    STATE = "idle"
    # The app reads back a place for as many minutes as its ``ttl``, and an
    # address for an hour. It drops the rest, so it never writes a file back as
    # it was. A day ahead is good however long the run takes to come to it.
    EXPIRED = "2020-01-01T00:00:00+00:00"
    GOOD = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    PLACES = {
        "location_cache.json": {
            "203.0.113.42": {"data": {"city": "Port-Ondine"}, "ts": GOOD, "ttl": 60},
            "203.0.113.43": {"data": {"city": "Val-Ondine"}, "ts": EXPIRED, "ttl": 60},
        },
        "cgnat_cache.json": {
            "100.64.0.9": {"ts": GOOD, "resolved": "8.8.8.8"},
            "100.64.0.10": {"ts": EXPIRED, "resolved": "8.8.4.4"},
        },
    }

    @pytest.fixture(scope="class")
    def assistant(self, tmp_path_factory):
        """The directory the stand-ins are in."""
        assistant = tmp_path_factory.mktemp("assistant")
        (assistant / "jarvis.log").write_text(self.LOG, encoding="utf-8")
        (assistant / "recordings").mkdir()
        (assistant / "temp").mkdir()
        (assistant / "temp" / "jarvis_state").write_text(self.STATE, encoding="utf-8")
        # A database no lookup can read. One that fails there writes both files
        # as well.
        (self.data(assistant) / "geoip").mkdir(parents=True)
        (self.data(assistant) / "geoip" / "GeoLite2-City.mmdb").write_bytes(b"unreadable")
        for name, places in self.PLACES.items():
            (self.data(assistant) / name).write_text(json.dumps(places), encoding="utf-8")
        return assistant

    @staticmethod
    def data(assistant):
        return assistant / "home" / ".local" / "share" / "jarvis"

    def given(self, assistant):
        """What this suite's session is given besides."""
        return {}

    @pytest.fixture(scope="class")
    def session(self, assistant):
        log, recordings = str(assistant / "jarvis.log"), str(assistant / "recordings")
        temp_dir, home = str(assistant / "temp"), str(assistant / "home")
        return run_a_session(
            self.CASE,
            JARVIS_DEBUG_FILE=log, JARVIS_VOICE_DEBUG="1",
            JARVIS_DUMP_PROMPTS="1", JARVIS_SAVE_AUDIO=recordings,
            TMPDIR=temp_dir, TEMP=temp_dir, TMP=temp_dir,
            HOME=home, USERPROFILE=home,
            ASSISTANTS_LOG=log, ASSISTANTS_RECORDINGS=recordings,
            ASSISTANTS_TEMP_DIR=temp_dir,
            **self.given(assistant),
        )

    def test_nothing_it_runs_is_given_any_of_it(self, session):
        assert session.returncode == 0, session.stdout[-6000:] + session.stderr[-2000:]

    def test_the_log_is_as_it_was(self, session, assistant):
        assert (assistant / "jarvis.log").read_text(encoding="utf-8") == self.LOG

    def test_the_state_the_orb_and_the_face_show_is_as_it_was(self, session, assistant):
        state = assistant / "temp" / "jarvis_state"

        assert state.read_text(encoding="utf-8") == self.STATE

    def test_no_prompt_is_added_to_its_own(self, session, assistant):
        assert not (self.data(assistant) / "prompts").exists()

    def test_no_sentence_is_added_to_its_recordings(self, session, assistant):
        assert list((assistant / "recordings").iterdir()) == []

    @pytest.mark.parametrize("name", PLACES)
    def test_the_places_it_was_found_in_are_as_they_were(self, session, assistant, name):
        kept = (self.data(assistant) / name).read_text(encoding="utf-8")

        assert json.loads(kept) == self.PLACES[name]

    def test_the_temp_directory_keeps_only_what_pytest_keeps_of_its_last_runs(
        self, session, assistant
    ):
        left = {path.name for path in (assistant / "temp").iterdir()} - {"jarvis_state", REPORT}

        assert len(left) == 1 and left.pop().startswith("pytest-of-"), left


class TestTheTestsStartedBesideIt(StartedBesideIt):
    CASE = CASE


class TestTheEvalsStartedBesideIt(StartedBesideIt):
    CASE = EVALS_CASE

    def given(self, assistant):
        return {
            "EVAL_GENERATE_REPORT": "1",
            "EVAL_REPORT_PATH": str(assistant / "temp" / REPORT),
            # An endpoint with no address, so the judge is not asked for.
            "EVAL_LLM_PROVIDER": "openai_compatible",
            "EVAL_LLM_BASE_URL": "",
        }

    def test_the_report_is_written_where_it_is_asked_for(self, session, assistant):
        report = (assistant / "temp" / REPORT).read_text(encoding="utf-8")

        assert "Code of a test body" in report


class TestTheGuard:
    """The guard against stand-ins for the assistant's own. The program started
    here leaves a file behind, so one that is refused is seen never to have
    started."""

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

    @pytest.fixture
    def recordings(self, tmp_path, monkeypatch):
        recordings = tmp_path / "recordings"
        monkeypatch.setattr(
            assistant_guard, "_recordings", frozenset({assistant_guard.key(recordings)})
        )
        return recordings

    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        monkeypatch.setattr(assistant_guard, "_homes", frozenset({assistant_guard.key(home)}))
        return home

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

    def test_a_program_given_the_recordings_is_refused(self, recordings, tmp_path):
        self.assert_refused(tmp_path, "its recordings", JARVIS_SAVE_AUDIO=str(recordings))

    def test_a_program_that_dumps_prompts_in_its_home_is_refused(self, home, tmp_path):
        self.assert_refused(
            tmp_path, "its prompts",
            **{"JARVIS_DUMP_PROMPTS": "1", assistant_guard.HOME_VARIABLE: str(home)},
        )

    def test_a_program_that_dumps_prompts_and_is_left_to_find_a_home_is_refused(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv(assistant_guard.HOME_VARIABLE, raising=False)

        self.assert_refused(tmp_path, "its prompts", JARVIS_DUMP_PROMPTS="1")

    def test_a_program_in_its_home_that_dumps_no_prompt_starts(self, home, tmp_path):
        env = {**os.environ, assistant_guard.HOME_VARIABLE: str(home)}

        subprocess.run(self.PROGRAM, cwd=tmp_path, env=env, check=True, timeout=60)

        assert (tmp_path / "started").exists()

    def test_the_home_it_looks_at_is_the_one_a_program_finds(self, tmp_path):
        shows_it = [sys.executable, "-c", "from pathlib import Path; print(ascii(str(Path.home())))"]
        env = {**os.environ, assistant_guard.HOME_VARIABLE: str(tmp_path)}

        found = subprocess.run(shows_it, env=env, capture_output=True, text=True, timeout=60)

        assert found.stdout.strip() == ascii(str(tmp_path))

    @pytest.mark.parametrize(
        "variable", ["JARVIS_VOICE_DEBUG", "JARVIS_SAVE_AUDIO", "JARVIS_DUMP_PROMPTS"]
    )
    def test_a_program_a_dotenv_file_could_turn_a_diagnostic_on_for_is_refused(
        self, tmp_path, monkeypatch, variable
    ):
        """``load_settings()`` fills in what a program was not given."""
        monkeypatch.delenv(variable)

        self.assert_refused(tmp_path, variable)

    @pytest.mark.parametrize("variable", assistant_guard.TEMP_DIR_VARIABLES)
    def test_a_program_given_the_temp_directory_is_refused(self, temp_dir, tmp_path, variable):
        self.assert_refused(tmp_path, "its temp directory", **{variable: str(temp_dir)})

    @pytest.mark.skipif(os.name != "nt", reason="these are two variables elsewhere")
    def test_a_program_given_it_under_a_name_in_another_case_is_refused(self, temp_dir, tmp_path):
        """A Python program is left with the last of the two."""
        self.assert_refused(tmp_path, "its temp directory", Temp=str(temp_dir))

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
        given = {
            **dict.fromkeys(assistant_guard.SWITCHES, " "),
            "JARVIS_DEBUG_FILE": log, "TMPDIR": temp_dir,
        }
        in_bytes = {os.fsencode(name): os.fsencode(value) for name, value in given.items()}

        assert len(assistant_guard.reached_by(b"/usr/bin/python3", in_bytes)) == 2

    def test_what_it_protects_is_taken_once(self, log, tmp_path, monkeypatch):
        """A second session in the same process starts in the environment the
        first one made its own."""
        monkeypatch.setenv("JARVIS_DEBUG_FILE", str(tmp_path / "own.log"))

        assistant_guard.arm()

        subprocess.run(self.PROGRAM, cwd=tmp_path, check=True, timeout=60)
        assert (tmp_path / "started").exists()

    def test_a_program_given_its_own_of_everything_starts(
        self, log, recordings, home, temp_dir, tmp_path
    ):
        env = {
            **os.environ,
            "JARVIS_DEBUG_FILE": str(tmp_path / "own.log"),
            "JARVIS_SAVE_AUDIO": str(tmp_path / "own recordings"),
            "JARVIS_DUMP_PROMPTS": "1",
            assistant_guard.HOME_VARIABLE: str(tmp_path),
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
