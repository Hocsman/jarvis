"""What keeps a run of the tests or the evals off the running assistant.

A developer's own Jarvis may run beside either, and a run starts in the same
environment, which leads to files of the assistant's:

* its log, the file ``JARVIS_DEBUG_FILE`` names, where ``JARVIS_VOICE_DEBUG``
  has the debug lines go;
* its recordings, in the directory ``JARVIS_SAVE_AUDIO`` names;
* its state, which its orb and its face show, in the system temp directory;
* its prompts, which ``JARVIS_DUMP_PROMPTS`` has it keep, and the places it was
  found in, both below the home directory.

``keep_the_run_off_it()`` takes them out of the run's reach, and arms the guard
below first. The ``conftest.py`` of the tests and the one of the evals call it
before anything imports the app, and the programs a run starts get their
environment from the run's. Both files also import two names from here:
``pytest_runtest_teardown``, which fails a test on what was refused while it
ran, and ``_pytest_keeps_its_own_directories``, which leaves what a failed test
wrote where pytest keeps it.

The guard is what notices a program that was given one of them all the same.
What it protects is what the environment the run started in names. ``arm()``
takes it, once, before any of those variables is changed.

From then on a program is refused, before it starts, when its environment

* names the assistant's log in ``JARVIS_DEBUG_FILE``, or its recordings in
  ``JARVIS_SAVE_AUDIO`` (a test may name its own there);
* sets ``JARVIS_DUMP_PROMPTS`` without a home directory of its own in ``HOME``,
  or in ``USERPROFILE`` on Windows;
* leaves out one of the settings that turn a diagnostic on, which
  ``load_settings()`` then fills in from a ``.env``;
* names the assistant's temp directory in ``TMPDIR``, ``TEMP`` or ``TMP``;
* names no directory that exists in any of those three: Python then finds the
  system's temp directory by itself.

Only ``ldconfig`` may be given an environment written out from nothing. It runs
none of the app's code, and ``ctypes`` gives it one on Linux, to find a library.

The refusal raises ``ReachesTheRunningAssistant`` and is recorded. The code
under test may swallow it, so the test fails at teardown on the record, naming
each program.

The guard sees the programs started through ``subprocess``, ``asyncio``'s
among them. It does not see one started any other way (``os.system``,
``multiprocessing``, Qt), which is clear of the assistant as long as it
inherits the run's own environment.

Nor does it see one that looks a place up. The places are out of reach of the
run's own process alone: a program finds them in the home directory, which it
shares with the developer.

``tests/test_the_suite_keeps_off_the_running_assistant.py`` holds this module to
all of it, in both suites.
"""

import atexit
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import FrozenSet, List, Mapping, Optional

import pytest

from config_guard import key

# The settings that have the app write to files of the developer's own.
LOG_VARIABLE = "JARVIS_DEBUG_FILE"
RECORDINGS_VARIABLE = "JARVIS_SAVE_AUDIO"
PROMPTS_VARIABLE = "JARVIS_DUMP_PROMPTS"
# Those that turn the writing on. A program may be left without the log's name,
# as the face's client leaves the renderer: nothing goes to the log while
# ``JARVIS_VOICE_DEBUG`` is blank.
SWITCHES = ("JARVIS_VOICE_DEBUG", RECORDINGS_VARIABLE, PROMPTS_VARIABLE)
DIAGNOSTIC_VARIABLES = (LOG_VARIABLE, *SWITCHES)

# What names the temp directory, in the order ``tempfile`` reads them.
TEMP_DIR_VARIABLES = ("TMPDIR", "TEMP", "TMP")

# What names the home directory, as ``Path.home()`` finds it.
HOME_VARIABLE = "USERPROFILE" if os.name == "nt" else "HOME"

# Both suites import the app under two names, which are distinct modules.
LOCATION_MODULES = ("jarvis.utils.location", "src.jarvis.utils.location")


class ReachesTheRunningAssistant(RuntimeError):
    """A program the run was starting would reach the running assistant."""


# The assistant's own, as ``key`` spells them. Set by ``arm()``. The temp
# directory may go by several names, one per variable.
_logs: FrozenSet[str] = frozenset()
_recordings: FrozenSet[str] = frozenset()
_homes: FrozenSet[str] = frozenset()
_temp_dirs: FrozenSet[str] = frozenset()

_armed = False
_refusals: List[str] = []

# The temp directory the run started with.
_system_temp_dir: Optional[str] = None


def keep_the_run_off_it() -> None:
    """Put the assistant's files out of the run's reach, before anything
    imports ``jarvis``: ``jarvis.debug`` reads where the log is once, at
    import. The first call decides, as the evals' ``conftest.py`` is imported
    under two names.

    The diagnostics are blank, which the app reads as unset. Were they absent,
    ``load_settings()`` would fill them in, here or in a program a test
    starts, from a ``.env`` found above the app's code, where a developer may
    keep them; and a Windows program does not inherit an empty one.

    The run gets a temp directory of its own, for this process and for every
    program it starts. This process keeps the places it looks up there.
    """
    global _system_temp_dir
    if _system_temp_dir is not None:
        return
    arm()
    for name in DIAGNOSTIC_VARIABLES:
        os.environ[name] = " "
    _system_temp_dir = tempfile.gettempdir()
    run_temp_dir = tempfile.mkdtemp(prefix="jarvis-tests-")
    # When the process ends rather than the session: what a thread left
    # running does in between stays there.
    atexit.register(shutil.rmtree, run_temp_dir, ignore_errors=True)
    for name in TEMP_DIR_VARIABLES:
        os.environ[name] = run_temp_dir
    tempfile.tempdir = run_temp_dir
    keep_the_places_looked_up_in(Path(run_temp_dir))


def keep_the_places_looked_up_in(directory: Path, replace=setattr) -> None:
    """Have the app look places up from empty caches, whose files are in
    ``directory``.

    The location module names its two files from the home directory and reads
    them when it is imported, so what it read is set aside as well: nothing is
    answered from a place the developer was found in. ``replace`` is for a
    caller that puts it all back, with ``monkeypatch.setattr``."""
    for name in LOCATION_MODULES:
        location = importlib.import_module(name)
        replace(location, "_LOCATION_CACHE_FILE", directory / "location_cache.json")
        replace(location, "_CGNAT_CACHE_FILE", directory / "cgnat_cache.json")
        replace(location, "_location_cache", {})
        replace(location, "_cgnat_resolution_cache", {})


@pytest.fixture(scope="session", autouse=True)
def _pytest_keeps_its_own_directories(tmp_path_factory):
    """Leave pytest's directories in the system temp directory.

    pytest keeps those of the last runs there, for a look at what a failed
    test left behind. Made in the run's own temp directory, they would go with
    it when the run ends.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", _system_temp_dir)
        tmp_path_factory.getbasetemp()


def arm() -> None:
    """Protect what the environment names now, and watch every program the
    run starts from here on. The first call decides."""
    global _armed, _logs, _recordings, _homes, _temp_dirs
    if _armed:
        return
    _armed = True
    _logs = named_by(os.environ, LOG_VARIABLE)
    _recordings = named_by(os.environ, RECORDINGS_VARIABLE)
    _homes = frozenset({key(Path.home())})
    _temp_dirs = temp_dirs_named_by(os.environ) | {key(tempfile.gettempdir())}
    # An audit hook sees every such program, whichever module starts it and
    # however that module imported ``subprocess``. It cannot be removed.
    sys.addaudithook(_refuse_a_program_that_reaches_it)


def named_by(environment: Mapping[str, str], variable: str) -> FrozenSet[str]:
    path = (environment.get(variable) or "").strip()
    return frozenset({key(path)} if path else ())


def temp_dirs_named_by(environment: Mapping[str, str]) -> FrozenSet[str]:
    # One that does not exist is as good as none: Python passes over it.
    named = (environment.get(name) for name in TEMP_DIR_VARIABLES)
    return frozenset(key(path) for path in named if path and os.path.isdir(path))


def reached_by(executable, environment: Mapping) -> List[str]:
    """What of the assistant's a program started this way reaches."""
    # POSIX takes names and values as bytes too. Windows takes a name in any
    # case, and leaves a Python program with the last of two spellings.
    spelt = str.upper if os.name == "nt" else str
    given = {
        spelt(os.fsdecode(name)): os.fsdecode(value) for name, value in environment.items()
    }
    variables = ", ".join(TEMP_DIR_VARIABLES)
    reached = []
    if named_by(given, LOG_VARIABLE) & _logs:
        reached.append(f"its log ({LOG_VARIABLE} names it)")
    if named_by(given, RECORDINGS_VARIABLE) & _recordings:
        reached.append(f"its recordings ({RECORDINGS_VARIABLE} names them)")
    if given.get(PROMPTS_VARIABLE, "").strip():
        home = named_by(given, HOME_VARIABLE)
        # Named none, Python finds the developer's by itself.
        if not home or home & _homes:
            reached.append(
                f"its prompts ({PROMPTS_VARIABLE} adds to them, in the home directory: "
                f"{HOME_VARIABLE} can name another)"
            )
    temp_dirs = temp_dirs_named_by(given)
    if temp_dirs & _temp_dirs:
        reached.append(f"its temp directory (one of {variables} names it)")
    if os.path.basename(os.fsdecode(executable or "")) != "ldconfig":
        if not temp_dirs:
            reached.append(f"its temp directory (none of {variables} names another)")
        left_out = [name for name in SWITCHES if name not in given]
        if left_out:
            reached.append(f"what a .env turns on ({', '.join(left_out)} left out)")
    return reached


def _refuse_a_program_that_reaches_it(event, args):
    if event != "subprocess.Popen":
        return
    executable, command, _, environment = args
    reached = reached_by(executable, os.environ if environment is None else environment)
    if reached:
        _refuse(f"{command!r:.200} would reach {' and '.join(reached)}")


def _refuse(refusal: str):
    # Not from the hook itself: pytest shows the arguments of the function that
    # raised, and the hook's hold the program's environment, more often than
    # not a copy of the developer's own.
    _refusals.append(refusal)
    raise ReachesTheRunningAssistant(
        f"this run keeps off the running assistant: {refusal}. "
        "Make the program's environment from os.environ, with places of its own "
        "for what it turns on."
    )


def take_refusals() -> List[str]:
    """What was refused since the last call, which no longer counts against a
    test."""
    taken = list(_refusals)
    _refusals.clear()
    return taken


def report(nodeid: str, refusals: List[str]) -> str:
    return (
        f"{len(refusals)} program(s) that would reach the running assistant were "
        f"refused by the end of {nodeid}; make a program's environment from "
        "os.environ, which conftest.py keeps clear of it, with places of its own "
        "for what it turns on:\n"
        + "\n".join(f"  - {refusal}" for refusal in refusals)
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item):
    """Fail a test on what was refused while it ran.

    A hook rather than a fixture, since pytest calls it even when a wider
    fixture could not be set up, and it resumes once those that end with the
    test have: a refusal in either counts against that test and no other.
    """
    try:
        return (yield)
    finally:
        refused = take_refusals()
        if refused:
            pytest.fail(report(item.nodeid, refused), pytrace=False)
