"""Yuba keeps no meal log.

No tool logs, lists or deletes meals, a new database has no table for
them and the dashboard has no page for them. A database that already
holds a `meals` table keeps it as it is, rows and all: they are the
user's, and nothing reads them or removes them.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from conftest import viewer_page_with_scripts

try:
    import flask  # noqa: F401

    _HAS_FLASK = True
except ImportError:
    _HAS_FLASK = False


def _tables(path: str) -> set:
    conn = sqlite3.connect(path)
    try:
        return {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
    finally:
        conn.close()


# ── The tools ─────────────────────────────────────────────────────────


@pytest.mark.unit
def test_no_builtin_tool_handles_meals():
    from src.jarvis.tools.registry import BUILTIN_TOOLS

    assert [name for name in BUILTIN_TOOLS if "meal" in name.lower()] == []


# ── The database ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_a_new_database_has_no_meals_table(tmp_path):
    from src.jarvis.memory.db import Database

    path = str(tmp_path / "new.db")
    Database(path, sqlite_vss_path=None).close()

    assert "meals" not in _tables(path)


@pytest.mark.unit
def test_a_meals_table_already_on_disk_keeps_its_rows(tmp_path):
    """Opening the database runs the schema every time; the rows an
    older install wrote must still be there afterwards."""
    from src.jarvis.memory.db import Database

    path = str(tmp_path / "older.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE meals (id INTEGER PRIMARY KEY, ts_utc TEXT NOT NULL, "
        "source_app TEXT NOT NULL, description TEXT NOT NULL, calories_kcal REAL)"
    )
    conn.execute(
        "INSERT INTO meals (ts_utc, source_app, description, calories_kcal) "
        "VALUES ('2026-05-04T12:00:00Z', 'stdin', 'a bowl of lentil soup', 310)"
    )
    conn.commit()
    conn.close()

    Database(path, sqlite_vss_path=None).close()

    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT description, calories_kcal FROM meals").fetchall()
    finally:
        conn.close()
    assert rows == [("a bowl of lentil soup", 310.0)]


# ── The dashboard ─────────────────────────────────────────────────────


@pytest.fixture()
def viewer(tmp_path, monkeypatch):
    """The viewer app on an isolated database with no meals table."""
    from desktop_app import memory_viewer
    from jarvis.memory.db import Database
    from jarvis.memory.graph import GraphMemoryStore

    db_path = str(tmp_path / "viewer.db")
    seed = Database(db_path, sqlite_vss_path=None)
    seed.upsert_conversation_summary(
        date_utc="2026-09-01", summary="one", topics=None, source_app="jarvis",
    )
    monkeypatch.setattr(memory_viewer, "_get_db_path", lambda: db_path)
    monkeypatch.setattr(
        memory_viewer, "load_settings",
        lambda: SimpleNamespace(db_path=db_path),
    )
    store = GraphMemoryStore(str(tmp_path / "graph.db"))
    monkeypatch.setattr(memory_viewer, "_graph_store", store)
    monkeypatch.setattr(memory_viewer, "_db_conn", None)
    memory_viewer.app.config["TESTING"] = True

    yield SimpleNamespace(client=memory_viewer.app.test_client())

    conn = memory_viewer._db_conn
    if conn is not None:
        conn.close()
    store.close()
    seed.close()


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_FLASK, reason="Flask not available")
class TestTheDashboardShowsNoMeals:

    def test_there_is_no_meals_route(self, viewer):
        assert viewer.client.get("/api/meals").status_code == 404

    def test_the_statistics_answer_on_a_database_with_no_meals_table(self, viewer):
        resp = viewer.client.get("/api/stats")

        assert resp.status_code == 200
        stats = resp.get_json()
        assert stats["total_memories"] == 1
        assert not [key for key in stats if "meal" in key]

    def test_the_page_offers_no_meals_tab(self, viewer):
        page = viewer_page_with_scripts(viewer.client)

        assert [line.strip() for line in page.splitlines() if "meal" in line.lower()] == []
