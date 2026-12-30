"""The cases of ``tests/running_assistant_case.py``, run as evals.

``tests/test_the_suite_keeps_off_the_running_assistant.py`` runs this file in a
pytest session of its own, with the evals' ``conftest.py`` over the cases. They
call no model.

The name keeps the file out of a run of the evals; a session given it by path
still collects it.
"""

import pytest

# As most evals import it: a second time, under this name.
import conftest  # noqa: F401

pytest.register_assert_rewrite("running_assistant_case")

from running_assistant_case import *  # noqa: E402,F401,F403
