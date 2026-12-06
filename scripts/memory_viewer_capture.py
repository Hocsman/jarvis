"""Capture the memory viewer pictures the README shows.

The viewer is a Flask page (``src/desktop_app/memory_viewer.py``) that
reads the diary and the knowledge graph from the database. A picture of
it must never show anyone's real memory, so this script builds a
throwaway profile in a temporary folder, seeds it with invented diary
entries and knowledge nodes, serves the viewer from it on a free
loopback port and renders the page offscreen in QtWebEngine. The
pictures come from the view's own ``grab()``: nothing reads the screen.

Usage:
    PYTHONPATH=src .mamba_env/bin/python scripts/memory_viewer_capture.py
    (on Windows: set PYTHONPATH=src, then .mamba_env\\python.exe ...)

Output:
    docs/img/memory-viewer-diary.png      the Diary tab
    docs/img/memory-viewer-knowledge.png  the Knowledge tab, one node open

Both are 2630x1974: a 1315x987 page at a zoom of 2. The PNGs are
re-saved through Pillow with ``optimize=True``, which is lossless.

Isolation: HOME, USERPROFILE, APPDATA, LOCALAPPDATA, the temporary
folders and ``JARVIS_CONFIG_PATH`` all point into the throwaway folder
before anything from ``jarvis`` is imported, and the debug log variables
are dropped, so the run neither reads nor writes the real profile. The
folder is removed at the end.

Rendering: offscreen QtWebEngine loses its GL context at random with
the GPU on, so the GPU is off and GL is software. ``--lang=en-GB`` keeps
the date fields reading dd/mm/yyyy whatever the machine's language.
On Linux CI also set ``QTWEBENGINE_DISABLE_SANDBOX=1``.

The script waits for what the page shows (the seeded counts in the
badges, the diary cards, the open node) rather than for fixed delays,
and exits non-zero if the page never gets there.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The page size in CSS pixels and the zoom it is rendered at.
PAGE_WIDTH, PAGE_HEIGHT, ZOOM = 1315, 987, 2.0

#: How long the page may take to reach each expected state.
STEP_TIMEOUT_MS = 20000

#: How long to let the frame catch up once the DOM shows a state. The
#: offscreen view paints in software, so ``grab()`` can return the frame
#: from before the last DOM change if taken straight away.
PAINT_SETTLE_MS = 2000

# ── Invented content ───────────────────────────────────────────────────────
#
# Nothing here comes from anyone's real memory. Keep it that way: the
# pictures are public.

#: (days ago, summary, topics)
DIARY: tuple[tuple[int, str, str], ...] = (
    (0, "The user asked for help planning a Saturday morning walk along the river path and wanted to know whether it would stay dry. The assistant checked the forecast, which showed a dry morning between 6°C and 9°C with a light westerly wind, and suggested setting off before ten to catch the low sun. The user also asked for a reminder to charge the camera batteries the evening before, which the assistant set for 20:00 on Friday.",
     "walking, weather forecast, reminders, photography"),
    (2, "The user was repotting tomato seedlings that had grown tall and thin on the windowsill and asked how deep to plant them. The assistant explained that tomato stems grow roots wherever they are buried, so the seedlings can go in up to their first true leaves. They then agreed on turning the pots every morning so the plants stop leaning towards the glass.",
     "gardening, tomatoes, houseplants"),
    (3, "The user was fixing a small Python script that renames holiday photos by the date they were taken, and one test kept failing by exactly one hour. The assistant noticed the camera timestamps were being read as UTC and suggested treating them as local time with zoneinfo. The user confirmed the tests passed after the change.",
     "programming, python, photography"),
    (5, "The user asked what would be worth looking at in the night sky this week. The assistant looked it up and reported that Jupiter is bright in the east after dusk and that the Geminid meteor shower peaks in mid-December. The user plans to try the new telescope from the garden on the next clear night.",
     "astronomy, weather forecast"),
    (6, "The user wanted to learn a chess opening that suits a beginner who likes quick development. The assistant walked through the first moves of the Italian Game and explained the idea behind each one. They played out two short lines together and the user asked to revisit castling rules next time.",
     "chess, learning"),
    (8, "The user asked for a short summary of a long article about how city tram networks were removed and later rebuilt. The assistant summarised the three main reasons the article gave and the user asked a follow-up question about how overhead lines are powered.",
     "reading, transport, news"),
    (9, "The user asked the assistant to set a timer for a 25-minute focus session and then another for a five-minute break. After the break the user asked for a quick recap of what had been planned for the afternoon.",
     "productivity, timers"),
    (11, "The user asked how to stop the shed door from swelling and sticking in wet weather. The assistant suggested planing a thin strip off the leading edge once the door is dry and sealing the bare wood afterwards. The user said they would wait for a dry weekend.",
     "home repairs, weather forecast"),
    (13, "The user practised a short guitar progression and asked why it sounded brighter than the minor key they expected. The assistant explained the Mixolydian mode and suggested two songs that use the same sound.",
     "music, guitar, learning"),
    (14, "The user asked for the weather for the week ahead before deciding which day to cycle to the library. The assistant reported rain early in the week and a dry, cold Thursday, and the user picked Thursday.",
     "weather forecast, cycling"),
    (16, "The user wanted a gentle stretching routine after a long day at the desk. The assistant suggested five stretches for the neck, shoulders and lower back, about a minute each, and the user asked for a reminder to do them at 18:00 on weekdays.",
     "wellbeing, reminders, routines"),
    (18, "The user asked the assistant to explain the difference between a refractor and a reflector telescope before buying one. The assistant compared the two for a beginner and the user chose a small refractor for its simple setup.",
     "astronomy, shopping"),
    (20, "The user asked for help writing a short, friendly message to a neighbour about borrowing a ladder. The assistant drafted two versions and the user kept the shorter one.",
     "writing, neighbours"),
    (21, "The user asked whether the seed potatoes in the shed were ready to plant. The assistant explained chitting and suggested waiting until the shoots were about two centimetres long.",
     "gardening, potatoes"),
    (23, "The user debugged a spreadsheet formula that returned an error for empty cells. The assistant suggested wrapping it in IFERROR and the user asked how to apply it down the whole column.",
     "programming, spreadsheets"),
    (25, "The user asked for the forecast for an evening walk and whether it was worth taking binoculars. The assistant reported clear skies after sunset and suggested looking for the Moon near Saturn.",
     "walking, astronomy, weather forecast"),
    (27, "The user asked for a summary of the news headlines in science and technology. The assistant read out four short items and the user asked to hear more about a new space telescope image.",
     "news, astronomy"),
    (30, "The user asked the assistant to keep a short list of books to read over the winter. The assistant added three titles the user named and confirmed it would remember the list.",
     "reading, lists"),
)

#: (name, description, data, access count, days since last seen, children)
#: under the World branch. Five children keep the canvas labels apart.
KNOWLEDGE = (
    ("Astronomy", "Night-sky events and observing tips the assistant looked up.",
     "The Geminid meteor shower peaks in mid-December.\n"
     "Jupiter is bright in the east after dusk this winter.\n"
     "A small refractor shows Jupiter's four largest moons.\n"
     "A telescope gives a steadier image after cooling outside for about 30 minutes.\n"
     "Refractors need little setup; reflectors gather more light for the price.",
     22, 1,
     (("Meteor showers", "When the main annual showers peak and how to watch them.",
       "Meteors are best seen after midnight, away from street lights.\n"
       "No telescope is needed: the eye takes in the widest view.",
       7, 6),)),
    ("Gardening", "Growing tips for vegetables and houseplants.",
     "Tomato stems grow roots where buried; plant up to the first true leaves.\n"
     "Seedlings on a windowsill lean towards the light; turn the pots daily.\n"
     "Seed potatoes are ready once their shoots are about 2 cm long.",
     15, 2, ()),
    ("Programming", "Programming facts that came up while fixing scripts.",
     "Camera EXIF timestamps carry no time zone.\n"
     "Python's zoneinfo module is in the standard library from 3.9.\n"
     "IFERROR wraps a spreadsheet formula and returns a fallback on error.",
     11, 6, ()),
    ("Music", "Music theory and practice notes.",
     "The Mixolydian mode is a major scale with a flattened seventh.\n"
     "It sounds brighter than a minor key but less settled than major.",
     6, 6, ()),
    ("Chess", "Openings and rules explained during practice.",
     "The Italian Game: 1.e4 e5 2.Nf3 Nc6 3.Bc4.\n"
     "Castling is not allowed through a square the opponent attacks.",
     8, 6, ()),
)

#: The node the Knowledge picture opens.
OPEN_NODE = "Astronomy"


# ── Throwaway profile ──────────────────────────────────────────────────────

def _isolate(profile: Path) -> Path:
    """Point every lookup of the real profile into ``profile``. Must run
    before anything from ``jarvis`` is imported. Returns the database path."""
    for sub in ("home", "data", "appdata", "localappdata", "tmp"):
        (profile / sub).mkdir(parents=True, exist_ok=True)
    for var in ("JARVIS_DEBUG_FILE", "JARVIS_VOICE_DEBUG", "XDG_CONFIG_HOME"):
        os.environ.pop(var, None)
    os.environ["HOME"] = os.environ["USERPROFILE"] = str(profile / "home")
    os.environ["APPDATA"] = str(profile / "appdata")
    os.environ["LOCALAPPDATA"] = str(profile / "localappdata")
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(profile / "tmp")

    db_path = profile / "data" / "jarvis.db"
    config = profile / "config.json"
    config.write_text(json.dumps({"db_path": str(db_path)}), encoding="utf-8")
    os.environ["JARVIS_CONFIG_PATH"] = str(config)

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_OPENGL"] = "software"
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--disable-gpu --disable-gpu-compositing --lang=en-GB")
    os.environ["LANG"] = "en_GB.UTF-8"
    return db_path


def _seed(db_path: Path) -> str:
    """Write the invented diary and graph. Returns the open node's id."""
    from jarvis.memory.db import Database
    from jarvis.memory.graph import GraphMemoryStore

    today = datetime.now().date()
    db = Database(str(db_path))
    try:
        for days_ago, summary, topics in DIARY:
            day = today - timedelta(days=days_ago)
            ts = datetime.combine(day, time(21, 0), tzinfo=timezone.utc).isoformat()
            db.upsert_conversation_summary(day.isoformat(), summary, topics=topics, ts_utc=ts)
    finally:
        db.conn.close()

    store = GraphMemoryStore(str(db_path))
    now = datetime.now(timezone.utc)
    history: list[tuple[int, str, str]] = []
    ids: dict[str, str] = {}

    def add(parent_id, name, description, data, count, days):
        node = store.create_node(name, description, data, parent_id=parent_id)
        ids[name] = node.id
        history.append((count, (now - timedelta(days=days)).isoformat(), node.id))
        return node.id

    try:
        for name, description, data, count, days, children in KNOWLEDGE:
            node_id = add("world", name, description, data, count, days)
            for child in children:
                add(node_id, *child)
        # A plausible history of use, so the detail panel is not all zeros.
        # World gets one too: the canvas sizes a node by its accesses, so
        # the hub of the picture is drawn at full size. The empty User and
        # Directives branches are hidden everywhere on the Knowledge tab.
        history += [(40, now.isoformat(), "root"), (40, now.isoformat(), "world")]
        store.conn.executemany(
            "UPDATE memory_nodes SET access_count = ?, last_accessed = ? WHERE id = ?",
            history)
        store.conn.commit()
    finally:
        store.close()
    return ids[OPEN_NODE]


# ── Rendering ──────────────────────────────────────────────────────────────

def _save_png(pixmap, out_path: Path) -> None:
    from PIL import Image
    from PyQt6.QtCore import QBuffer, QIODevice

    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not pixmap.save(buffer, "PNG"):
        raise RuntimeError(f"could not encode {out_path.name}")
    from io import BytesIO
    image = Image.open(BytesIO(bytes(buffer.data()))).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "PNG", optimize=True)
    print(f"  saved {out_path} ({image.width}x{image.height})", flush=True)


def _capture(url: str, open_node_id: str, out_dir: Path) -> int:
    from PyQt6.QtCore import QTimer, QUrl
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWidgets import QApplication

    app = QApplication([sys.argv[0], "--disable-gpu"])
    view = QWebEngineView()
    view.resize(int(PAGE_WIDTH * ZOOM), int(PAGE_HEIGHT * ZOOM))
    view.show()
    outcome = {"code": 1}

    # Root and World: the badge leaves out the empty User and Directives.
    node_count = 2 + sum(1 + len(children) for *_, children in KNOWLEDGE)
    badges_ready = (
        f"document.getElementById('stats-memories').textContent === '{len(DIARY)}'"
        f" && document.getElementById('stats-nodes').textContent === '{node_count}'"
        f" && document.querySelectorAll('.memory-card').length > 0"
        f" && document.querySelectorAll('.topic-tag').length > 0")
    node_selector = f'.tree-node[data-node-id="{open_node_id}"]'
    node_open = (
        f"!!document.querySelector('{node_selector}.selected')"
        f" && (document.querySelector('#detail-sidebar .detail-name') || {{}}).textContent === '{OPEN_NODE}'")

    def fail(message: str) -> None:
        print(f"  failed: {message}", file=sys.stderr, flush=True)
        app.exit(1)

    def wait_for(condition: str, label: str, then) -> None:
        deadline = [STEP_TIMEOUT_MS]

        def poll() -> None:
            def checked(ok) -> None:
                if ok:
                    QTimer.singleShot(PAINT_SETTLE_MS, then)
                elif deadline[0] <= 0:
                    fail(f"the page never showed {label}")
                else:
                    deadline[0] -= 200
                    QTimer.singleShot(200, poll)
            view.page().runJavaScript(f"!!({condition})", checked)
        poll()

    def run(code: str) -> None:
        view.page().runJavaScript(code)

    def grab(name: str) -> None:
        _save_png(view.grab(), out_dir / name)

    def finish() -> None:
        outcome["code"] = 0
        app.exit(0)

    def knowledge() -> None:
        grab("memory-viewer-knowledge.png")
        finish()

    def open_node() -> None:
        run(f"document.querySelector('{node_selector}').click()")
        wait_for(node_open, f"the {OPEN_NODE} node open", knowledge)

    def graph_tab() -> None:
        run("document.querySelector('.tab[data-tab=\"graph\"]').click()")
        wait_for(f"!!document.querySelector('{node_selector}')", "the knowledge tree", open_node)

    def diary() -> None:
        grab("memory-viewer-diary.png")
        graph_tab()

    def loaded(ok: bool) -> None:
        if not ok:
            fail(f"could not load {url}")
            return
        view.setZoomFactor(ZOOM)
        wait_for(badges_ready, "the seeded diary and node counts", diary)

    view.loadFinished.connect(loaded)
    view.load(QUrl(url))
    code = app.exec()
    view.close()
    return code if code else outcome["code"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "img",
                        help="folder the two PNGs are written to (default: docs/img)")
    args = parser.parse_args()
    out_dir = args.out.resolve()

    profile = Path(tempfile.mkdtemp(prefix="memory-viewer-capture-"))
    try:
        db_path = _isolate(profile)
        sys.path.insert(0, str(REPO_ROOT / "src"))
        open_node_id = _seed(db_path)

        from werkzeug.serving import make_server
        from desktop_app import memory_viewer

        served = Path(memory_viewer._get_db_path()).resolve()
        if served != db_path.resolve():
            print(f"  refusing: the viewer would read {served}", file=sys.stderr)
            return 1

        server = make_server("127.0.0.1", 0, memory_viewer.app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            print(f"Memory viewer capture, output dir: {out_dir}", flush=True)
            return _capture(f"http://127.0.0.1:{server.server_port}/", open_node_id, out_dir)
        finally:
            server.shutdown()
            server.server_close()
            _close_viewer_connections(memory_viewer)
    finally:
        shutil.rmtree(profile, ignore_errors=True)
        if profile.exists():
            print(f"  note: could not remove {profile}", file=sys.stderr)


def _close_viewer_connections(memory_viewer) -> None:
    """Release the database the viewer opened, so the throwaway folder
    can be removed (Windows refuses to delete an open file)."""
    if memory_viewer._db_conn is not None:
        memory_viewer._db_conn.close()
    for holder in (memory_viewer._graph_store, memory_viewer._activity_db):
        if holder is not None:
            holder.close()


if __name__ == "__main__":
    raise SystemExit(main())
