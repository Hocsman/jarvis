"""The graphics card's rows on the dashboard's stats card, drawn by the
real page (``desktop_app.spec.md``, "Dashboard", "System stats").

The page runs in a process of its own (``dashboard_stats_child.py``, see
``dashboard_child_runner.py``), with a stand-in for the card, so no
driver is asked.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("PyQt6.QtWebEngineWidgets")

from dashboard_child_runner import run_dashboard_child  # noqa: E402

pytestmark = pytest.mark.unit

CHILD = Path(__file__).resolve().parent / "dashboard_stats_child.py"
GiB = 2 ** 30


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return run_dashboard_child(CHILD, tmp_path_factory.mktemp("dashboard-stats"))


def _empty(width: str) -> bool:
    return re.fullmatch(r"0(%|px)?", width.strip()) is not None


def _french(gigabytes: float) -> str:
    return f"{gigabytes:.1f}".replace(".", ",")


class TestTheCardsRows:

    def test_with_no_card_the_rows_claim_nothing(self, report):
        rows = report["no_card"]

        assert rows["gpu_title"], "the first reading should have been drawn"
        assert not re.search(r"\d", rows["gpu"])
        assert not re.search(r"\d", rows["vram"])
        assert _empty(rows["gpu_bar"]) and _empty(rows["vram_bar"])

    def test_with_no_card_the_tooltips_say_no_card_can_be_read(self, report):
        """The same words on both rows, and other words once a card is read."""
        no_card, with_a_card = report["no_card"], report["with_a_card"]

        assert no_card["gpu_title"] and no_card["gpu_title"] == no_card["vram_title"]
        assert with_a_card["gpu_title"] != no_card["gpu_title"]
        assert with_a_card["vram_title"] != no_card["vram_title"]

    def test_the_cards_load_is_drawn(self, report):
        pushed, rows = report["pushed"], report["with_a_card"]

        assert rows["gpu"] == f"{pushed['util']}%"
        assert rows["gpu_bar"] == f"{pushed['util']}%"

    def test_its_video_memory_is_drawn_in_gigabytes_and_as_a_share(self, report):
        pushed, rows = report["pushed"], report["with_a_card"]

        assert _french(round(pushed["used"] / GiB, 1)) in rows["vram"]
        assert _french(round(pushed["total"] / GiB, 1)) in rows["vram"]
        assert rows["vram_bar"] == f"{round(100 * pushed['used'] / pushed['total'])}%"

    def test_a_card_that_is_gone_puts_the_rows_back_as_they_were(self, report):
        assert report["card_gone"] == report["no_card"]
