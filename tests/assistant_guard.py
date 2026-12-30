"""The suite's guard against a program that reaches the running assistant.

A developer's own Jarvis may run beside the suite. Its log is the file
``JARVIS_DEBUG_FILE`` names, and its state, which its orb and its face show, is
a file in the system temp directory. ``tests/conftest.py`` takes both out of
the run's environment, and the programs the tests start get theirs from it.
This guard is what notices a program that was given one of them all the same.

What it protects is what the environment the run started in names: the log, if
it named one, and the temp directory. ``arm()`` takes them, once;
``conftest.py`` calls it before it changes any of those variables.

From then on a program is refused, before it starts, when its environment

* names the assistant's log in ``JARVIS_DEBUG_FILE`` (a test may name a file
  of its own there);
* names the assistant's temp directory in ``TMPDIR``, ``TEMP`` or ``TMP``;
* names no directory that exists in any of those three, as one written out from
  nothing does: Python then finds the system's temp directory by itself. Only
  ``ldconfig`` is let through, which runs none of the app's code: ``ctypes``
  gives it such an environment on Linux, to find a library.

The refusal raises ``ReachesTheRunningAssistant`` and is recorded. The code
under test may swallow it, so the test fails at teardown on the record, naming
each program.

The guard sees the programs started through ``subprocess``, ``asyncio``'s
among them. It does not see one started any other way (``os.system``,
``multiprocessing``, Qt), which is clear of the assistant as long as it
inherits the run's own environment.

``tests/test_the_suite_keeps_off_the_running_assistant.py`` holds the guard to
all of this.
"""

import os
import sys
import tempfile
from typing import FrozenSet, List, Mapping

import pytest

from config_guard import key

# The file the app's debug lines go to, and the switch that turns them on.
LOG_VARIABLE = "JARVIS_DEBUG_FILE"
DEBUG_VARIABLES = (LOG_VARIABLE, "JARVIS_VOICE_DEBUG")

# What names the temp directory, in the order ``tempfile`` reads them.
TEMP_DIR_VARIABLES = ("TMPDIR", "TEMP", "TMP")


class ReachesTheRunningAssistant(RuntimeError):
    """A program the suite was starting would reach the running assistant."""


# The assistant's log and temp directory, as ``key`` spells them. Set by
# ``arm()``. The temp directory may go by several names, one per variable.
_logs: FrozenSet[str] = frozenset()
_temp_dirs: FrozenSet[str] = frozenset()

_armed = False
_refusals: List[str] = []


def arm() -> None:
    """Protect what the environment names now, and watch every program the
    run starts from here on. The first call decides."""
    global _armed, _logs, _temp_dirs
    if _armed:
        return
    _armed = True
    _logs = log_named_by(os.environ)
    _temp_dirs = temp_dirs_named_by(os.environ) | {key(tempfile.gettempdir())}
    # An audit hook sees every such program, whichever module starts it and
    # however that module imported ``subprocess``. It cannot be removed.
    sys.addaudithook(_refuse_a_program_that_reaches_it)


def log_named_by(environment: Mapping[str, str]) -> FrozenSet[str]:
    path = (environment.get(LOG_VARIABLE) or "").strip()
    return frozenset({key(path)} if path else ())


def temp_dirs_named_by(environment: Mapping[str, str]) -> FrozenSet[str]:
    # One that does not exist is as good as none: Python passes over it.
    named = (environment.get(name) for name in TEMP_DIR_VARIABLES)
    return frozenset(key(path) for path in named if path and os.path.isdir(path))


def reached_by(executable, environment: Mapping) -> List[str]:
    """What of the assistant's a program started this way reaches."""
    # POSIX takes names and values as bytes too.
    given = {os.fsdecode(name): os.fsdecode(value) for name, value in environment.items()}
    variables = ", ".join(TEMP_DIR_VARIABLES)
    reached = []
    if log_named_by(given) & _logs:
        reached.append(f"its log ({LOG_VARIABLE} names it)")
    temp_dirs = temp_dirs_named_by(given)
    if temp_dirs & _temp_dirs:
        reached.append(f"its temp directory (one of {variables} names it)")
    elif not temp_dirs and os.path.basename(os.fsdecode(executable or "")) != "ldconfig":
        reached.append(f"its temp directory (none of {variables} names another)")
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
        f"the test suite keeps off the running assistant: {refusal}. "
        "Make the program's environment from os.environ."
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
        "os.environ, which conftest.py keeps clear of it:\n"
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
