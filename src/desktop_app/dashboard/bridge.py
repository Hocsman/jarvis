"""Python<->JS bridge for the HUD dashboard.

Exposed to the page over ``QWebChannel`` as ``window.jarvis``. The page
calls slots (``submitQuery``, ``openSettings``, ``refreshStats``,
``refreshWeather``, ``ready``), reads one property (``weatherAvailable``,
which ``weatherAvailableChanged`` announces) and listens to signals
(``statsUpdated``, ``stateChanged``, ``weatherUpdated``, ``replyReceived``
…). Complex payloads cross as JSON strings to keep the channel
marshalling trivial.

The bridge owns three timers:
- a system-stats timer that pushes CPU / RAM / disk (psutil) and the
  graphics card's load and video memory (NVML, ``gpu.py``),
- a JarvisState poll that maps the shared cross-process voice state to
  an orb accent colour + status label, and
- a weather timer, running only while there is weather to fetch.

Chat is wired by the host (the tray): it sets ``submit_fn`` to the
daemon submission callable and calls ``deliver_reply`` / ``deliver_busy``
when the daemon answers, which re-emit as signals to the page. It also
hands over ``open_settings``, the settings window the page's gear opens,
and calls ``reload_settings`` each time the settings are saved.
"""

from __future__ import annotations

import json
from typing import Any, Callable, NamedTuple, Optional

from PyQt6.QtCore import QObject, QTimer, pyqtProperty, pyqtSignal, pyqtSlot

from desktop_app.dashboard.gpu import GpuReader, GpuReading
from jarvis.debug import debug_log
from jarvis.state import get_jarvis_state
from jarvis.utils.weather_now import fetch_weather_summary
from jarvis.utils.location import get_location_info


# JarvisState.value -> (orb accent RGB, status label FR)
_STATE_VIEW = {
    "asleep":               ((90, 120, 150),  "Endormi"),
    "idle":                 ((56, 216, 232),  "En écoute du mot d'éveil…"),
    "listening":            ((70, 224, 160),  "Je vous écoute…"),
    "thinking":             ((240, 185, 90),  "Réflexion…"),
    "speaking":             ((90, 160, 255),  "Réponse…"),
    "dictating":            ((70, 224, 160),  "Dictée…"),
    "dictation_processing": ((240, 185, 90),  "Transcription…"),
}
_STATE_DEFAULT = ((56, 216, 232), "En écoute du mot d'éveil…")


# Preparation-phase id -> French label. The engine emits neutral ids so it
# stays language-agnostic; the wording lives here, in the presenting layer,
# alongside the other user-facing strings of this window.
_STAGE_VIEW = {
    "routing":    "🔧 Choix des outils…",
    "memory":     "🧠 Consultation de la mémoire…",
    "planning":   "🗺️ Préparation du plan…",
    "generating": "✍️ Rédaction de la réponse…",
    "tool":       "⚙️ Utilisation de {detail}…",
}
_STAGE_DEFAULT = "⏳ Traitement…"

_WEATHER_INTERVAL_MS = 600_000


def stage_label(stage_id: str, detail: Optional[str] = None) -> str:
    """Human-readable label for a preparation phase.

    Unknown ids fall back to a generic label rather than raising: a newer
    engine emitting a stage this build doesn't know about should degrade to
    "working on it", never break the window.
    """
    template = _STAGE_VIEW.get(stage_id, _STAGE_DEFAULT)
    if "{detail}" in template:
        return template.format(detail=detail or "un outil")
    return template


def parse_chat_ipc_line(line: str):
    """Parse a daemon ``__CHAT__:`` line into ``(kind, data)``.

    Returns None when the line isn't a chat event, and ``(None, None)``
    for a chat line whose payload is malformed (the caller still counts it
    as consumed, so a bad payload isn't re-handled as a log line).

    Lives here — free of Qt and of the web view — so the wire contract can
    be tested in the suite's own process; the window builds a QtWebEngine
    view, which is built only in a process of its own (Chromium aborts a
    process whose QApplication has no program name).
    """
    from jarvis.daemon import CHAT_IPC_PREFIX
    if not line.startswith(CHAT_IPC_PREFIX):
        return None
    try:
        payload = json.loads(line[len(CHAT_IPC_PREFIX):])
    except Exception:
        return (None, None)
    if not isinstance(payload, dict):
        return (None, None)
    return (payload.get("type"), payload.get("data"))


def dispatch_chat_ipc_line(line: str, bridge) -> bool:
    """Route a daemon chat event line to ``bridge``. Returns True if the
    line was a chat event (consumed), False otherwise.

    ``start`` needs no action: ``submitQuery`` already put the orb into its
    thinking state locally when the user sent the message.
    """
    parsed = parse_chat_ipc_line(line)
    if parsed is None:
        return False
    kind, data = parsed
    if kind == "token":
        bridge.deliver_token(data)
    elif kind == "stage":
        bridge.deliver_stage(data)
    elif kind == "complete":
        bridge.deliver_reply(data)
    elif kind == "busy":
        bridge.deliver_busy()
    elif kind == "delegation_done":
        texte = data.get("texte") if isinstance(data, dict) else None
        if isinstance(texte, str) and texte.strip():
            bridge.deliver_report(texte)
    return True


class _WeatherSettings(NamedTuple):
    """What the weather depends on in the settings. With location on and
    no city set, the city is looked up from the location ones, a lookup
    that may reach the network (``location.spec.md``), so it runs again
    only when one of these changes."""
    location_enabled: bool
    city: str
    language: str
    ip_address: Optional[str]
    auto_detect: bool
    resolve_cgnat_public_ip: bool
    cache_minutes: Any

    @classmethod
    def of(cls, cfg: Optional[Any]) -> "_WeatherSettings":
        """Read from ``cfg``; with none, location counts as off."""
        if cfg is None:
            return cls(False, "", "en", None, True, True, 60)
        return cls(
            location_enabled=bool(getattr(cfg, "location_enabled", False)),
            city=(getattr(cfg, "weather_city", "") or "").strip(),
            language=(getattr(cfg, "response_language", "") or "").strip().lower() or "en",
            ip_address=getattr(cfg, "location_ip_address", None),
            auto_detect=getattr(cfg, "location_auto_detect", True),
            resolve_cgnat_public_ip=getattr(cfg, "location_cgnat_resolve_public_ip", True),
            cache_minutes=getattr(cfg, "location_cache_minutes", 60),
        )


class _WeatherRelay(QObject):
    """Carries a finished fetch from its worker thread to the bridge's
    thread, where the settings it was asked under are compared with the
    current ones. It is not on the channel: the page can neither call it
    nor hear it."""
    done = pyqtSignal(int, object)     # (settings generation, reading or None)


class DashboardBridge(QObject):
    # Python -> JS
    statsUpdated = pyqtSignal(str)     # JSON: {cpu, ram, disk_used, disk_total, disk_pct, gpu}; gpu null for no card
    stateChanged = pyqtSignal(str)     # JSON: {accent:[r,g,b], status:"…"}
    weatherUpdated = pyqtSignal(str)   # JSON: {temp, loc, desc, icon, hum, wind, feels}; {} for none
    weatherAvailableChanged = pyqtSignal(bool)  # weatherAvailable's notify signal
    userEcho = pyqtSignal(str)         # echo the user's message into the transcript
    stageChanged = pyqtSignal(str)     # localised label for the running phase
    tokenReceived = pyqtSignal(str)    # content delta while the reply generates
    replyReceived = pyqtSignal(str)    # assistant reply text (authoritative)
    busy = pyqtSignal()                # daemon busy with another query
    reportReceived = pyqtSignal(str)   # a Claude Code report, with no turn of its own

    def __init__(
        self,
        submit_fn: Optional[Callable[[str], None]] = None,
        open_settings: Optional[Callable[[], None]] = None,
        cfg: Optional[Any] = None,
        parent: Optional[QObject] = None,
        gpu_reader: Optional[Callable[[], Optional[GpuReading]]] = None,
    ) -> None:
        super().__init__(parent)
        self._submit_fn = submit_fn
        self._open_settings = open_settings
        self._read_gpu = gpu_reader if gpu_reader is not None else GpuReader().read
        self._last_state: Optional[str] = None
        self._chat_pending: bool = False

        self._weather_settings: Optional[_WeatherSettings] = None
        self._weather_city: Optional[str] = None
        self._language = "en"
        self._read_weather_settings(cfg)
        # Bumped whenever the weather settings change: a reading asked for
        # under an older generation answers settings that no longer hold.
        self._weather_generation: int = 0
        # The generation of the fetch on its way, if any.
        self._weather_in_flight: Optional[int] = None
        self._weather_relay = _WeatherRelay(self)
        self._weather_relay.done.connect(self._weather_fetched)

        # System stats: poll every 2 s.
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._emit_stats)
        self._stats_timer.start(2000)

        # Voice state: poll the cross-process JarvisState at 5 Hz so the
        # orb tracks listening/thinking/speaking without a heavy loop.
        self._state_timer = QTimer(self)
        self._state_timer.timeout.connect(self._emit_state_if_changed)
        self._state_timer.start(200)

        # Weather: refresh every 10 min only when location is enabled AND a city is known
        self._weather_timer = QTimer(self)
        self._weather_timer.timeout.connect(self._fetch_weather_async)
        if self.weatherAvailable:
            self._weather_timer.start(_WEATHER_INTERVAL_MS)

    def _read_weather_settings(self, cfg: Optional[Any]) -> None:
        """Read what the weather depends on (``_WeatherSettings``); with no
        ``cfg`` the saved settings are loaded. When none of it changed
        since the last read, the city found then still holds and nothing
        is looked up again."""
        if cfg is None:
            try:
                from jarvis.config import load_settings
                cfg = load_settings()
            except Exception:
                cfg = None

        settings = _WeatherSettings.of(cfg)
        if settings == self._weather_settings:
            return
        self._weather_settings = settings
        self._language = settings.language

        city = settings.city
        if settings.location_enabled and not city:
            try:
                loc_info = get_location_info(
                    config_ip=settings.ip_address,
                    auto_detect=settings.auto_detect,
                    resolve_cgnat_public_ip=settings.resolve_cgnat_public_ip,
                    location_cache_minutes=settings.cache_minutes,
                )
                if loc_info and loc_info.get("city"):
                    city = loc_info["city"].strip()
            except Exception:
                pass

        self._weather_city = city if (settings.location_enabled and city) else None

    def _weather_query(self) -> Optional[tuple]:
        """``(city, language)`` to ask the weather for, or None when there
        is no weather to fetch (location off or no city known)."""
        if self._weather_city is None:
            return None
        return (self._weather_city, self._language)

    # ── setters used by the host (tray) ────────────────────────────────
    def set_submit_fn(self, fn: Optional[Callable[[str], None]]) -> None:
        self._submit_fn = fn

    def reload_settings(self, cfg: Optional[Any] = None) -> None:
        """The settings were saved: read again what the weather depends on
        (``cfg``, or the saved settings when none is given).

        Whenever that changes what the weather would be asked for, the page
        is handed an empty reading, since the one it shows answers the old
        settings, and a fetch still on its way is no longer wanted: it asks
        nothing more and its reading is dropped. Then location turned off
        stops the weather timer and tells the page there is no weather;
        location turned on, or another city or language, fetches at once
        and restarts the timer. Settings that leave the weather as it was
        change nothing.
        """
        before = self._weather_query()
        self._read_weather_settings(cfg)
        query = self._weather_query()
        if query == before:
            debug_log("dashboard settings re-read: the weather is unchanged", "desktop")
            return

        self._weather_generation += 1
        self.weatherUpdated.emit("{}")
        if (query is None) != (before is None):
            self.weatherAvailableChanged.emit(query is not None)
        if query is None:
            debug_log("dashboard settings re-read: weather off (location off or no city known)", "desktop")
            self._weather_timer.stop()
            return
        debug_log("dashboard settings re-read: weather on, or its city or language changed; fetching now", "desktop")
        self._weather_timer.start(_WEATHER_INTERVAL_MS)
        self._fetch_weather_async()

    def deliver_stage(self, payload: Any) -> None:
        """Called by the host when the engine enters a preparation phase.

        Translates the neutral stage id into this window's wording. Like
        tokens, this never clears ``_chat_pending``: the reply is still on
        its way.
        """
        if not isinstance(payload, dict):
            return
        stage_id = payload.get("stage")
        if not stage_id:
            return
        self.stageChanged.emit(stage_label(str(stage_id), payload.get("detail")))

    def deliver_token(self, chunk: Optional[str]) -> None:
        """Called by the host for each content delta while generating.

        Deliberately does NOT clear ``_chat_pending``: the reply is still
        in flight, so the orb keeps its thinking state until the completed
        reply lands. Progressive display only — ``deliver_reply`` remains
        authoritative for the final text.
        """
        if not chunk:
            return
        self.tokenReceived.emit(str(chunk))

    def deliver_reply(self, text: Optional[str]) -> None:
        """Called by the host when the daemon returns a reply."""
        self._chat_pending = False
        self._emit_state(force=True)  # settle the orb out of THINKING
        if text:
            self.replyReceived.emit(str(text))

    def deliver_report(self, text: Optional[str]) -> None:
        """A Claude Code job ended. Its report arrives with no turn of its
        own, so it neither settles nor starts anything: a task typed here
        is never spoken, and this is where it is read."""
        if text:
            self.reportReceived.emit(str(text))

    def deliver_busy(self) -> None:
        self._chat_pending = False
        self._emit_state(force=True)
        self.busy.emit()

    # ── JS -> Python ───────────────────────────────────────────────────
    @pyqtSlot(str)
    def submitQuery(self, text: str) -> None:
        """The page sent a chat message. Echo it, then forward to the
        daemon submission callable if wired (else no-op preview)."""
        text = (text or "").strip()
        if not text:
            return
        self.userEcho.emit(text)
        if self._submit_fn is not None:
            self._chat_pending = True
            self._emit_state(force=True)  # orb -> THINKING while generating
            try:
                self._submit_fn(text)
            except Exception as exc:
                debug_log(f"dashboard submitQuery failed: {exc}", "desktop")
                self._chat_pending = False
                self._emit_state(force=True)
                self.replyReceived.emit("(échec d'envoi au daemon)")
        else:
            # Standalone preview without a daemon.
            self.replyReceived.emit("(aperçu — pas de daemon connecté)")

    @pyqtSlot()
    def openSettings(self) -> None:
        """The page's gear was clicked. The settings window is modal, so it
        opens once this call has returned, not inside it."""
        if self._open_settings is None:
            return
        debug_log("dashboard gear: opening the settings window", "desktop")
        QTimer.singleShot(0, self._open_settings)

    @pyqtSlot()
    def refreshStats(self) -> None:
        """The page's ⟳ on the stats card: a reading now, not at the next tick."""
        self._emit_stats()

    @pyqtSlot()
    def refreshWeather(self) -> None:
        """The page's ⟳ on the weather card. With no weather to fetch this
        does nothing; the page keeps that button disabled then."""
        debug_log(f"dashboard weather refresh (available={self.weatherAvailable})", "desktop")
        self._fetch_weather_async()

    @pyqtProperty(bool, notify=weatherAvailableChanged)
    def weatherAvailable(self) -> bool:
        """Whether there is weather to fetch: location on and a city known.
        It changes only in ``reload_settings``, which announces it with
        ``weatherAvailableChanged``."""
        return self._weather_query() is not None

    @pyqtSlot()
    def ready(self) -> None:
        """The page finished wiring; push an initial frame so it isn't
        blank until the first timer tick."""
        self._emit_stats()
        self._emit_state(force=True)
        self._fetch_weather_async()

    # ── weather ────────────────────────────────────────────────────────
    def _fetch_weather_async(self) -> None:
        """Fetch the weather on a worker thread, one fetch per settings
        generation at a time: a refresh or a tick while one is on its way
        would bring the same weather, so it adds nothing. A fetch asked
        under older settings does not hold back one for the new ones."""
        query = self._weather_query()
        if query is None:
            return
        if self._weather_in_flight == self._weather_generation:
            debug_log("dashboard weather fetch already on its way; skipped", "desktop")
            return
        generation = self._weather_generation
        self._weather_in_flight = generation
        city, language = query
        relay = self._weather_relay
        import threading

        def still_wanted() -> bool:
            # Asked from the worker before each request. The generation
            # only grows, so a fetch no longer wanted never is again.
            return generation == self._weather_generation

        def _work():
            data = None
            try:
                data = fetch_weather_summary(city, language=language, still_wanted=still_wanted)
            except Exception as exc:
                debug_log(f"dashboard weather fetch failed: {exc}", "desktop")
            # Queued onto the bridge's thread, failed or not, so the
            # in-flight mark is cleared there.
            relay.done.emit(generation, data)

        threading.Thread(target=_work, name="dashboard-weather", daemon=True).start()

    def _weather_fetched(self, generation: int, data: Optional[dict]) -> None:
        """A fetch came back; this runs on the bridge's thread. A reading
        asked under settings that have changed since is dropped: location
        may be off now, or the city another."""
        if self._weather_in_flight == generation:
            # Cleared before the push, so a refresh sent on seeing this
            # weather is never turned away.
            self._weather_in_flight = None
        if generation != self._weather_generation:
            debug_log("dashboard weather reading dropped: the settings changed while it was on its way", "desktop")
            return
        if data:
            self.weatherUpdated.emit(json.dumps(data, ensure_ascii=False))

    # ── internal emitters ──────────────────────────────────────────────
    def _emit_stats(self) -> None:
        try:
            import psutil
            vm = psutil.virtual_memory()
            du = psutil.disk_usage("/")
            payload = {
                "cpu": round(psutil.cpu_percent(interval=None)),
                "ram": round(vm.percent),
                "disk_used": round(du.used / 1e9),
                "disk_total": round(du.total / 1e9),
                "disk_pct": round(du.percent),
                "gpu": self._gpu_stats(),
            }
            self.statsUpdated.emit(json.dumps(payload))
        except Exception as exc:
            debug_log(f"dashboard stats failed: {exc}", "desktop")

    def _gpu_stats(self) -> Optional[dict]:
        """The graphics card's part of a stats reading, or None when there
        is no card to read: the page then shows its placeholders. A card
        with no memory is no reading, since a share of nothing would be
        made up. Never raises, so the other stats are always pushed."""
        try:
            reading = self._read_gpu()
        except Exception as exc:
            debug_log(f"dashboard GPU reading failed: {exc}", "desktop")
            return None
        if reading is None or reading.mem_total <= 0:
            return None
        return {
            "util": round(reading.util),
            "vram_used_gb": round(reading.mem_used / 2 ** 30, 1),
            "vram_total_gb": round(reading.mem_total / 2 ** 30, 1),
            "vram_pct": round(100 * reading.mem_used / reading.mem_total),
        }

    def _current_jarvis_state(self) -> str:
        try:
            st = get_jarvis_state().state
            return getattr(st, "value", str(st))
        except Exception:
            return "idle"

    def _emit_state_if_changed(self) -> None:
        if self._chat_pending:
            return  # held at THINKING until the reply lands
        st = self._current_jarvis_state()
        if st != self._last_state:
            self._emit_state(state=st)

    def _emit_state(self, state: Optional[str] = None, force: bool = False) -> None:
        # A pending text-chat query overrides the polled voice state so the
        # orb pulses THINKING during generation.
        if self._chat_pending:
            st = "thinking"
        else:
            st = state if state is not None else self._current_jarvis_state()
        self._last_state = st
        accent, label = _STATE_VIEW.get(st, _STATE_DEFAULT)
        self.stateChanged.emit(json.dumps({"accent": list(accent), "status": label}))
