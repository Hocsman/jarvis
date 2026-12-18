"""The tray says where the conversation goes, without being asked.

Privacy is the point of this assistant, and with a cloud chat model what
he says does leave the machine. A line under the status line and the
icon's tooltip say so in plain words, or that everything stays home, and
never claim home on a guess.

She reads her settings once, as she starts, but other readers do not
wait for her (the Memory Viewer's passes read them when clicked), so
while she listens the line names the receivers of both readings.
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


def _shown_for(**overrides) -> str:
    """The menu line the tray words for settings with ``overrides``."""
    import desktop_app.app as app_mod
    from jarvis.llm import conversation_destination

    where = conversation_destination(_settings(**overrides))
    return app_mod._conversation_destination_texts(where)[0]


HOME = {}
CLOUD = {"llm_provider": "anthropic"}


class _Settings:
    """What load_settings returns, changeable mid-test like the file.

    ``rejected`` is a value the loader cannot convert, the one way the
    real loader fails: a file that is not JSON reads as the defaults.
    """

    def __init__(self):
        self.current = _settings()
        self.rejected = False

    def load(self):
        if self.rejected:
            raise ValueError("could not convert string to float: 'sk-secret-value'")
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


def _daemon_launches(monkeypatch, launch):
    """Daemon subprocesses the tray launches come from ``launch``; anything
    else it runs, such as git reading the checkout's commit, runs for
    real."""
    import desktop_app.app as app_mod

    real_popen = app_mod.subprocess.Popen

    def popen(args, *rest, **kwargs):
        if "jarvis.main" not in args:
            return real_popen(args, *rest, **kwargs)
        return launch()

    monkeypatch.setattr(app_mod.subprocess, "Popen", popen)
    monkeypatch.setattr("desktop_app.chat_window._decision_writer", None)


@pytest.fixture
def launched(monkeypatch):
    _daemon_launches(monkeypatch, _DaemonProcess)


@pytest.fixture
def launch_fails(monkeypatch):
    def refuse():
        raise OSError("the interpreter could not be started")

    _daemon_launches(monkeypatch, refuse)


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


def _menu_opened(tray) -> None:
    tray.menu.aboutToShow.emit()


# ── What it says ──────────────────────────────────────────────────────


def test_a_cloud_chat_is_named(tray, settings):
    settings.current = _settings(**CLOUD)
    _menu_opened(tray)

    assert _line(tray) == "☁️ Conversation → Anthropic"
    assert _tooltip(tray) == "Jarvis: conversation → Anthropic"


def test_everything_on_this_computer_says_so(tray, settings):
    _menu_opened(tray)

    assert _line(tray) == "🏠 Conversation stays on this computer"
    assert _tooltip(tray) == "Jarvis: conversation stays on this computer"


def test_a_server_on_the_network_says_your_network(tray, settings):
    settings.current = _settings(llm_provider="openai_compatible",
                                 llm_base_url="http://192.168.1.20:1234/v1")
    _menu_opened(tray)

    assert _line(tray) == "🏠 Conversation stays on your network"


def test_several_receivers_are_all_named(tray, settings):
    settings.current = _settings(llm_provider="anthropic",
                                 embedding_provider="openai_compatible",
                                 embedding_base_url="https://embed.example.net/v1")
    _menu_opened(tray)

    assert _line(tray) == "☁️ Conversation → Anthropic, embed.example.net"


def test_rejected_settings_never_keep_an_old_answer(tray, settings):
    _menu_opened(tray)
    settings.rejected = True
    _menu_opened(tray)

    assert _line(tray) == "❔ Conversation: destination unknown"
    assert _tooltip(tray) == "Jarvis: conversation destination unknown"


def test_the_line_cannot_be_clicked(tray):
    assert tray.conversation_destination_action.isEnabled() is False


def test_the_line_is_in_the_menu(tray):
    assert tray.conversation_destination_action in tray.menu.actions()


# ── When it is read ───────────────────────────────────────────────────


def test_it_is_read_when_the_menu_is_built(tray):
    assert _line(tray) == _shown_for(**HOME)


def test_it_is_read_again_when_the_menu_opens(tray, settings):
    settings.current = _settings(**CLOUD)
    _menu_opened(tray)

    assert _line(tray) == _shown_for(**CLOUD)


def test_a_start_reads_it(tray, settings, launched):
    settings.current = _settings(**CLOUD)

    tray.start_daemon()

    assert tray.is_listening
    assert _line(tray) == _shown_for(**CLOUD)


def test_settings_saved_while_she_is_stopped_are_shown_at_once(tray, settings, monkeypatch):
    """Stopped, the line says what her next start will read."""
    _settings_saved(monkeypatch, settings, restart=False, **CLOUD)

    tray.show_settings()

    assert _line(tray) == _shown_for(**CLOUD)


def test_while_she_listens_what_she_read_at_her_start_stays_named(
    tray, settings, launched, monkeypatch
):
    """She reads her settings once, when she starts. A provider changed in
    Settings without the restart still has her sending to the old one."""
    settings.current = _settings(**CLOUD)
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=False, **HOME)

    tray.show_settings()
    _menu_opened(tray)

    assert _line(tray) == _shown_for(**CLOUD)


def test_while_she_listens_a_receiver_saved_without_restart_is_named_at_once(
    tray, settings, launched, monkeypatch
):
    """The Memory Viewer's passes read the settings when clicked, not when
    she started: a cloud saved without the restart is reachable at once,
    and a line still saying home would be the one lie this line exists to
    prevent."""
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=False, **CLOUD)

    tray.show_settings()

    assert _line(tray) == _shown_for(**CLOUD)


def test_a_restart_after_saving_shows_the_new_settings(
    tray, settings, launched, monkeypatch
):
    settings.current = _settings(**CLOUD)
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=True, **HOME)
    monkeypatch.setattr(tray, "stop_daemon", lambda *a, **k: setattr(tray, "is_listening", False))

    tray.show_settings()

    assert tray.is_listening
    assert _line(tray) == _shown_for(**HOME)


def test_once_she_stops_it_says_what_her_next_start_will_read(
    tray, settings, launched, monkeypatch
):
    settings.current = _settings(**CLOUD)
    tray.start_daemon()
    _settings_saved(monkeypatch, settings, restart=False, **HOME)
    tray.show_settings()

    tray.is_listening = False
    tray._refresh_daemon_actions()

    assert _line(tray) == _shown_for(**HOME)


def test_a_cancelled_setup_wizard_that_saved_a_page_is_shown(tray, settings, monkeypatch):
    """The wizard's pages save as they go: cancelled while she is stopped,
    nothing starts her, and the tooltip must not keep the old answer."""
    from PyQt6.QtWidgets import QWizard

    class _Wizard:
        def exec(self):
            settings.current = _settings(**CLOUD)
            return QWizard.DialogCode.Rejected

    monkeypatch.setattr("desktop_app.setup_wizard.SetupWizard", _Wizard)

    tray.show_setup_wizard()

    assert not tray.is_listening
    assert _tooltip(tray) == "Jarvis: conversation → Anthropic"


def test_a_failed_start_shows_what_the_settings_say(tray, settings, launch_fails):
    settings.current = _settings(**CLOUD)

    tray.start_daemon()

    assert not tray.is_listening
    assert _line(tray) == _shown_for(**CLOUD)


# ── What it leaves in the log ─────────────────────────────────────────


@pytest.fixture
def debug_lines(monkeypatch):
    import desktop_app.app

    lines = []
    monkeypatch.setattr(desktop_app.app, "debug_log",
                        lambda message, category="": lines.append((message, category)))
    return lines


def test_only_a_change_leaves_a_debug_line(tray, settings, debug_lines):
    _menu_opened(tray)
    _menu_opened(tray)
    settings.current = _settings(**CLOUD)
    _menu_opened(tray)

    assert len(debug_lines) == 1
    assert debug_lines[0][1] == "desktop"


def test_the_unknown_line_names_the_kind_of_error_not_its_message(
    tray, settings, debug_lines
):
    """The message may quote a value from the settings, a key included."""
    settings.rejected = True
    _menu_opened(tray)

    (message, _category), = debug_lines
    assert "ValueError" in message
    assert "sk-secret-value" not in message
