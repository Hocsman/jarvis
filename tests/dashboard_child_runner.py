"""Runs a script that drives the real dashboard in a process of its own.

QtWebEngine is built only in a child process: Chromium aborts the process
when the QApplication has no program name, which the suite's shared one
may lack, and an abort there would end the whole run. The child prints
one ``REPORT:`` line of JSON, which is what this returns.

The name keeps it out of the suite's collection.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def run_dashboard_child(script: Path, home: Path) -> dict:
    """Run ``script`` with ``home`` as its working, temporary and config
    directory, and return the report it printed."""
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        # Offscreen GPU contexts are lost at random; the page needs no GPU.
        "QTWEBENGINE_CHROMIUM_FLAGS": "--disable-gpu",
        # The Linux runners refuse the user namespaces Chromium's sandbox
        # needs; the child loads only files it wrote and the dashboard's own.
        "QTWEBENGINE_DISABLE_SANDBOX": "1",
        # The assistant's state file lives in the temp directory, and a new
        # state manager writes to it: the child's must not reach the live one.
        "TMP": str(home), "TEMP": str(home), "TMPDIR": str(home),
        "XDG_CONFIG_HOME": str(home / "config"),
        "JARVIS_CONFIG_PATH": str(home / "config" / "config.json"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    child = subprocess.run(
        [sys.executable, str(script)],
        cwd=home, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180,
    )
    lines = [line for line in child.stdout.splitlines() if line.startswith("REPORT:")]
    assert child.returncode == 0 and lines, (
        f"the child ended with {child.returncode}\n"
        f"--- stdout ---\n{child.stdout[-3000:]}\n--- stderr ---\n{child.stderr[-3000:]}"
    )
    return json.loads(lines[-1].removeprefix("REPORT:"))
