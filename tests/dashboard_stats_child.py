"""The dashboard's stats card, drawn by the real page in a process of its own.

``test_dashboard_gpu_on_page.py`` runs this script and reads the one
``REPORT:`` line it prints. It builds the real ``DashboardWindow`` (page,
channel and bridge) with a stand-in for the graphics card, then reports
what the card's rows show with no card, with one, and once it is gone.

The name keeps it out of the suite's collection.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt6.QtWebEngineWidgets import QWebEngineView  # noqa: E402,F401  (before the QApplication)
from PyQt6.QtWidgets import QApplication  # noqa: E402

# Chromium aborts the process when the application has no program name.
app = QApplication(["dashboard-stats-child"])

import jarvis.config  # noqa: E402

# No config: the bridge then has no location, so no weather is fetched.
jarvis.config.load_settings = lambda *args, **kwargs: None

import desktop_app.dashboard.bridge as bridge_module  # noqa: E402
from desktop_app.dashboard.gpu import GpuReading  # noqa: E402

card = {"reading": None}


class StandInCard:
    """Answers with whatever ``card`` holds, so no driver is asked."""

    def read(self):
        return card["reading"]


bridge_module.GpuReader = StandInCard

import desktop_app.dashboard_window as dashboard_window  # noqa: E402


def drain(until, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    app.processEvents()
    return until()


def run_js(page, script, timeout=5.0):
    result = []
    page.runJavaScript(script, 0, result.append)
    drain(lambda: result, timeout)
    return result[0] if result else None


window = dashboard_window.DashboardWindow(submit_fn=lambda text: None, open_settings=lambda: None)
window.resize(1200, 800)
window.show()
page = window.view.page()

loads = []
window.view.loadFinished.connect(loads.append)
drain(lambda: loads, 30.0)
drain(lambda: run_js(page, "jarvis !== null", timeout=1.0) is True, 15.0)

ROWS = (
    "JSON.stringify({"
    "gpu: document.getElementById('gpu-pct').textContent,"
    "gpu_bar: document.getElementById('gpu-bar').style.width,"
    "vram: document.getElementById('vram-gb').textContent,"
    "vram_bar: document.getElementById('vram-bar').style.width,"
    "gpu_title: document.getElementById('gpu-row').title,"
    "vram_title: document.getElementById('vram-row').title})"
)


def shown():
    return json.loads(run_js(page, ROWS) or "{}")


def push(reading, until):
    card["reading"] = reading
    window.bridge.refreshStats()
    drain(lambda: until(shown()), 5.0)
    return shown()


report = {}
# The page asks for a first reading once it has wired the bridge. The rows'
# tooltips are written by a reading alone (the markup has none), so a
# tooltip shows that the first reading, with no card, has been drawn.
drain(lambda: bool(shown().get("gpu_title")), 5.0)
report["no_card"] = shown()

reading = GpuReading(57, int(11.4 * 2 ** 30), 16 * 2 ** 30)
report["pushed"] = {"util": reading.util, "used": reading.mem_used, "total": reading.mem_total}
report["with_a_card"] = push(reading, lambda rows: rows.get("gpu") == f"{reading.util}%")
report["card_gone"] = push(None, lambda rows: rows.get("gpu") != f"{reading.util}%")

print("REPORT:" + json.dumps(report), flush=True)
window.close()
app.processEvents()
