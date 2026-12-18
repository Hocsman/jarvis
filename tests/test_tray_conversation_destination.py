"""The tray says where the conversation goes, without being asked.

Privacy is the point of this assistant, and with a cloud chat model what
he says does leave the machine. A line under the status line and the
icon's tooltip say so in plain words, or that everything stays home, and
never claim home on a guess.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _settings(**overrides):
    base = {
        "llm_provider": "ollama",
        "ollama_base_url": "http://127.0.0.1:11434",
        "llm_base_url": "",
        "embedding_provider": "",
        "embedding_base_url": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _Settings:
    """What load_settings returns, changeable mid-test like the file."""

    def __init__(self):
        self.current = _settings()
        self.unreadable = False

    def load(self):
        if self.unreadable:
            raise ValueError("config.json is not valid JSON")
        return self.current


@pytest.fixture
def settings(monkeypatch):
    import jarvis.config

    stand_in = _Settings()
    monkeypatch.setattr(jarvis.config, "load_settings", stand_in.load)
    return stand_in


class _DaemonProcess:
    """A daemon subprocess that is running and prints nothing."""

    def __init__(self):
        self.stdin = MagicMock()
        self.stdout = None
        self.pid = 4242
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def launched(monkeypatch):
    """Daemon subprocesses the tray launches are stand-ins; anything else it
    runs, such as git reading the checkout's commit, runs for real."""
    import desktop_app.app as app_mod

    real_popen = app_mod.subprocess.Popen

    def popen(args, *rest, **kwargs):
        if "jarvis.main" not in args:
            return real_popen(args, *rest, **kwargs)
        return _DaemonProcess()

    monkeypatch.setattr(app_mod.subprocess, "Popen", popen)
    monkeypatch.setattr("desktop_app.chat_window._decision_writer", None)


@pytest.fixture
def tray(qapp, settings):
    """The tray app with its heavy parts stubbed, a real menu and real
    daemon entries."""
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QMenu

    import desktop_app.app as app_mod

    app = app_mod.JarvisSystemTray.__new__(app_mod.JarvisSystemTray)
    app.app = qapp
    app.tray_icon = MagicMock()
    app.is_bundled = False
    app.is_listening = False
    app.daemon_process = None
    app.daemon_thread = None
    app._daemon_stopping = False
    app._app_revision = None
    app.chat_window = None
    app.dashboard_window = None
    app.log_reader_threads = []
    app.log_signals = app_mod.LogSignals()
    app.update_icon = lambda: None
    app.toggle_action = QAction()
    app.quick_stop_action = QAction()
    app.setup_wizard_action = QAction()
    app.status_action = QAction()
    app.menu = QMenu()
    app._attach_conversation_destination(app.menu)
    return app


def _settings_saved(monkeypatch, settings, restart: bool, **saved):
    """Settings is opened, ``saved`` is written to the file, and the offer
    to restart her is answered ``restart``."""
    from PyQt6.QtWidgets import QDialog, QMessageBox

    import desktop_app.settings_window

    class _SavedSettings:
        def exec(self):
            settings.current = _settings(**saved)
            return QDialog.DialogCode.Accepted

    answer = QMessageBox.StandardButton.Yes if restart else QMessageBox.StandardButton.No
    monkeypatch.setattr(desktop_app.settings_window, "SettingsWindow", _SavedSettings)
    monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_kwargs: answer)


def _line(tray) -> str:
    return tray.conversation_destination_action.text()


def _tooltip(tray) -> str:
    return tray.tray_icon.setToolTip.call_args.args[0]


# ── What it says ──────────────────────────────────────────────────────


def test_a_cloud_chat_is_named(tray, settings):
    settings.current = _settings(llm_provider="anthropic")
    tray._refresh_conversation_destination()

    assert _line(tray) == "☁️ Conversation → Anthropic"
    assert _tooltip(tray) == "Jarvis: conversation → Anthropic"


def test_everything_on_this_computer_says_so(tray, settings):
    tray._refresh_conversation_destination()

    assert _line(tray) == "🏠 Conversation stays on this computer"
    assert _tooltip(tray) == "Jarvis: conversation stays on this computer"


def test_a_server_on_the_network_says_your_network(tray, settings):
    settings.current = _settings(llm_provider="openai_compatible",
                                 llm_base_url="http://192.168.1.20:1234/v1")
    tray._refresh_conversation_destination()

    assert _line(tray) == "🏠 Conversation stays on your network"


def test_several_receivers_are_all_named(tray, settings):
    settings.current = _settings(llm_provider="anthropic",
                                 embedding_provider="openai_compatible",
                                 embedding_base_url="https://embed.example.net/v1")
    tray._refresh_conversation_destination()

    assert _line(tray) == "☁️ Conversation → Anthropic, embed.example.net"


def test_unreadable_settings_never_keep_an_old_answer(tray, settings):
    tray._refresh_conversation_destination()
    settings.unreadable = True
    tray._refresh_conversation_destination()

    assert _line(tray) == "❔ Conversation: destination unknown"
    assert _tooltip(tray) == "Jarvis: conversation destination unknown"


def test_the_line_cannot_be_clicked(tray):
    assert tray.conversation_destination_action.isEnabled() is False


def test_the_line_is_in_the_menu(tray):
    assert tray.conversation_destination_action in tray.menu.actions()


# ── When it is read ───────────────────────────────────────────────────


def test_it_is_read_when_the_menu_is_built(tray):
    assert _line(tray) == "🏠 Conversation stays on this computer"


def test_it_is_read_again_when_the_menu_opens(tray, settings):
    settings.current = _settings(llm_provider="anthropic")
    tray.menu.aboutToShow.emit()

    assert _line(tray) == "☁️ Conversation → Anthropic"


def test_a_start_reads_it(tray, settings, launched):
    settings.current = _settings(llm_provider="anthropic")

    tray.start_daemon()

    assert tray.is_listening
    assert _line(tray) == "☁️ Conversation → Anthropic"


def test_settings_saved_while_she_is_stopped_are_shown_at_once(tray, settings, monkeypatch):
    """Stopped, the line says what her next start will read."""
    _settings_saved(monkeypatch, settings, restart=False, llm_provider="anthropic")

    tray.show_settings()

    assert _line(tray) == "☁️ Conversation → Anthropic"


def test_while_she_listens_it_says_what_she_read_at_her_start(
    tray, settings, launched, monkeypatch
):
    """She reads her settings once, when she starts. A provider changed in
    Settings without the restart still has her sending to the old one, and
    the line must not claim the new one before she does."""
    settings.current = _settings(llm_provider="anthropic")
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=False)

    tray.show_settings()
    tray.menu.aboutToShow.emit()

    assert _line(tray) == "☁️ Conversation → Anthropic"


def test_a_restart_after_saving_shows_the_new_settings(
    tray, settings, launched, monkeypatch
):
    settings.current = _settings(llm_provider="anthropic")
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=True)
    monkeypatch.setattr(tray, "stop_daemon", lambda *a, **k: setattr(tray, "is_listening", False))

    tray.show_settings()

    assert tray.is_listening
    assert _line(tray) == "🏠 Conversation stays on this computer"


def test_once_she_stops_it_says_what_her_next_start_will_read(
    tray, settings, launched, monkeypatch
):
    settings.current = _settings(llm_provider="anthropic")
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=False)
    tray.show_settings()

    tray.is_listening = False
    tray._refresh_daemon_actions()

    assert _line(tray) == "🏠 Conversation stays on this computer"


# ── What it leaves in the log ─────────────────────────────────────────


def test_only_a_change_leaves_a_debug_line(tray, settings, monkeypatch):
    import desktop_app.app

    lines = []
    monkeypatch.setattr(desktop_app.app, "debug_log",
                        lambda message, category="": lines.append((message, category)))

    tray._refresh_conversation_destination()
    tray._refresh_conversation_destination()
    settings.current = _settings(llm_provider="anthropic")
    tray._refresh_conversation_destination()

    assert len(lines) == 1
    assert lines[0][1] == "desktop"
