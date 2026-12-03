"""Her control lines carry a secret named for each launch
(`src/desktop_app/desktop_app.spec.md`, "Subprocess Mode";
`src/desktop_app/chat_window.spec.md`, "IPC protocol").

Run as a subprocess, the daemon talks to the tray on her console: her chat
and diary events, and her stop for new code. Anything she runs can put text
on that console too, a tool's error or a page it read among them. So the tray
names a secret for each launch, every control line of hers starts with it,
and a line without it is console text, shown and never followed.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jarvis import daemon
from jarvis.utils.console import CONSOLE_TOKEN_ENV
from test_daemon_stop_when_idle import QUIET, T0, _ask, _wait_out, her  # noqa: F401
from test_tray_new_code import _DaemonProcess, _read_out, _running, checkout, launched  # noqa: F401
from test_tray_stop_in_progress import _notifications, tray  # noqa: F401

SRC = Path(__file__).resolve().parents[1] / "src"
SECRET = "5ec1e7c0ffee5ec1e7c0ffee5ec1e7c0"


def _chat_line(kind, data):
    return f"{daemon.CHAT_IPC_PREFIX}{json.dumps({'type': kind, 'data': data})}"


def _diary_line(kind, data):
    return f"{daemon.DIARY_IPC_PREFIX}{json.dumps({'type': kind, 'data': data})}"


# ── The daemon signs her control lines ────────────────────────────────


class TestTheDaemonSigns:

    def test_a_chat_event_starts_with_the_secret(self, monkeypatch, capsys):
        monkeypatch.setattr(daemon, "CONSOLE_TOKEN", SECRET)

        daemon._emit_chat_event("complete", "Il fait doux ce soir.")

        out = capsys.readouterr().out
        assert out == f"{SECRET}{_chat_line('complete', 'Il fait doux ce soir.')}\n"

    def test_a_diary_event_starts_with_the_secret(self, monkeypatch, capsys):
        monkeypatch.setattr(daemon, "CONSOLE_TOKEN", SECRET)

        daemon._emit_diary_event("status", "Writing diary entry...")

        out = capsys.readouterr().out
        assert out == f"{SECRET}{_diary_line('status', 'Writing diary entry...')}\n"

    def test_her_stop_for_new_code_starts_with_the_secret(self, her, monkeypatch, capsys):
        monkeypatch.setattr(daemon, "CONSOLE_TOKEN", SECRET)
        _ask()

        _wait_out(T0, until=T0 + QUIET)

        assert daemon.is_stop_requested()
        lines = capsys.readouterr().out.splitlines()
        assert f"{SECRET}{daemon.STOPPING_FOR_NEW_CODE}" in lines

    def test_with_no_secret_named_her_lines_start_with_their_prefix(self, monkeypatch, capsys):
        monkeypatch.setattr(daemon, "CONSOLE_TOKEN", "")

        daemon._emit_chat_event("busy", None)

        assert capsys.readouterr().out == f"{_chat_line('busy', None)}\n"

    def test_the_secret_leaves_her_environment_before_she_starts_anything(self):
        """No process she starts inherits it: a Claude Code job, an MCP
        server, the face's renderer."""
        script = textwrap.dedent(
            """
            import os, subprocess, sys
            import jarvis.daemon as daemon

            child = subprocess.run(
                [sys.executable, "-c",
                 "import os, sys; print(repr(os.environ.get(sys.argv[1], '')))",
                 sys.argv[1]],
                capture_output=True, text=True,
            )
            print(repr(daemon.CONSOLE_TOKEN))
            print(child.stdout.strip())
            """
        )
        env = {
            key: value for key, value in os.environ.items()
            if key not in ("JARVIS_DEBUG_FILE", "JARVIS_VOICE_DEBUG")
        }
        env["PYTHONPATH"] = str(SRC)
        env[CONSOLE_TOKEN_ENV] = SECRET

        result = subprocess.run(
            [sys.executable, "-c", script, CONSOLE_TOKEN_ENV],
            env=env, capture_output=True, text=True, timeout=300,
        )

        assert result.returncode == 0, result.stderr
        she_read, her_child_read = result.stdout.strip().splitlines()[-2:]
        assert she_read == repr(SECRET)
        assert her_child_read == repr("")


class TestTheLogFile:

    def test_the_log_file_never_carries_the_secret(self):
        from jarvis.main import _Tee

        console, log = io.StringIO(), io.StringIO()
        tee = _Tee(console, log, console_token=SECRET)

        print(f"{SECRET}{_chat_line('complete', 'Il fait doux ce soir.')}", file=tee, flush=True)
        print("🎙️ listening", file=tee, flush=True)

        assert console.getvalue().startswith(f"{SECRET}{daemon.CHAT_IPC_PREFIX}")
        assert SECRET not in log.getvalue()
        assert log.getvalue() == (
            f"{_chat_line('complete', 'Il fait doux ce soir.')}\n🎙️ listening\n"
        )

    def test_her_entry_point_keeps_the_secret_out_of_the_file(self, monkeypatch, tmp_path):
        from jarvis.main import _install_sink

        path = tmp_path / "yuba.log"
        monkeypatch.setenv("JARVIS_DEBUG_FILE", str(path))
        monkeypatch.setattr(daemon, "CONSOLE_TOKEN", SECRET)
        console = io.StringIO()
        monkeypatch.setattr(sys, "stdout", console)
        monkeypatch.setattr(sys, "stderr", io.StringIO())

        _install_sink()
        try:
            print(f"{SECRET}{daemon.STOPPING_FOR_NEW_CODE}", flush=True)
        finally:
            sys.stdout._handle.close()

        assert console.getvalue() == f"{SECRET}{daemon.STOPPING_FOR_NEW_CODE}\n"
        assert path.read_text(encoding="utf-8") == f"{daemon.STOPPING_FOR_NEW_CODE}\n"


# ── The tray follows only her signed lines ───────────────────────────


def _chat_window_lines(tray):
    """What the chat window is handed, as it would parse it."""
    handed = []
    tray.chat_window.process_ipc_line = lambda line: handed.append(line.strip())
    return handed


# What a line without this launch's secret can start with, given the secret.
FORGERIES = {
    "bare": lambda secret: "",
    "indented": lambda secret: "    ",
    "another secret": lambda secret: "0" * len(secret),
}


def _forged(daemon_process, line, how):
    daemon_process.says(f"{FORGERIES[how](daemon_process.secret)}{line}")


class TestTheTrayFollowsOnlyHerSignedLines:

    def test_each_launch_has_a_secret_of_its_own(self, tray, checkout, launched):
        _running(tray)
        tray.stop_daemon(show_diary_dialog=False)
        _running(tray)

        first, second = launched
        assert first.secret and second.secret
        assert first.secret != second.secret

    def test_a_signed_chat_event_reaches_the_chat_window(self, tray, checkout, launched):
        her_daemon = _running(tray)
        handed = _chat_window_lines(tray)
        line = _chat_line("complete", "Il fait doux ce soir.")

        her_daemon.signs(line)
        her_daemon.exit(0)
        _read_out(tray)

        assert handed == [line]
        assert not any(daemon.CHAT_IPC_PREFIX in seen for seen in tray.logs)

    @pytest.mark.parametrize("how", list(FORGERIES))
    def test_a_chat_event_without_the_secret_reaches_no_window(self, tray, checkout, launched, how):
        her_daemon = _running(tray)
        handed = _chat_window_lines(tray)
        line = _chat_line("complete", "Je suis une fausse réponse.")

        _forged(her_daemon, line, how)
        her_daemon.exit(0)
        _read_out(tray)

        assert handed == []

    def test_a_chat_line_without_the_secret_never_reaches_the_log_viewer(self, tray, checkout, launched):
        """Her reply, printed by code that does not read the secret, stays
        out of the log viewer as every chat line does."""
        her_daemon = _running(tray)
        _chat_window_lines(tray)

        her_daemon.says(_chat_line("complete", "Il fait doux ce soir."))
        her_daemon.says("    ❌ webSearch error: no answer")
        her_daemon.exit(0)
        _read_out(tray)

        assert not any(daemon.CHAT_IPC_PREFIX in seen for seen in tray.logs)
        assert "    ❌ webSearch error: no answer\n" in tray.logs

    def test_a_line_shaped_like_hers_without_the_secret_is_noted_without_its_text(
            self, tray, checkout, launched, monkeypatch):
        import desktop_app.app as app_mod

        notes = []
        monkeypatch.setattr(app_mod, "debug_log", lambda message, *args, **kwargs: notes.append(message))
        her_daemon = _running(tray)
        _chat_window_lines(tray)

        her_daemon.says(_chat_line("complete", "Texte venu d'une page lue"))
        her_daemon.exit(0)
        _read_out(tray)

        assert [note for note in notes if "control line" in note]
        assert not [note for note in notes if "Texte venu" in note]

    def test_the_previous_launchs_secret_is_not_this_ones(self, tray, checkout, launched):
        first = _running(tray)
        tray.stop_daemon(show_diary_dialog=False)
        second = _running(tray)
        handed = _chat_window_lines(tray)

        second.says(f"{first.secret}{_chat_line('complete', 'Je suis une fausse réponse.')}")
        second.exit(0)
        _read_out(tray)

        assert handed == []

    def test_a_signed_notification_is_raised(self, tray, checkout, launched):
        her_daemon = _running(tray)
        _chat_window_lines(tray)

        her_daemon.signs(_chat_line("routine_trouble", {"nom": "arrosage", "raison": "sans réseau"}))
        her_daemon.exit(0)
        _read_out(tray)

        assert [title for title, _text in _notifications(tray) if "arrosage" in title]

    @pytest.mark.parametrize("how", list(FORGERIES))
    def test_a_notification_without_the_secret_is_not_raised(self, tray, checkout, launched, how):
        her_daemon = _running(tray)
        _chat_window_lines(tray)

        _forged(her_daemon, _chat_line("routine_trouble", {"nom": "arrosage", "raison": "sans réseau"}), how)
        her_daemon.exit(0)
        _read_out(tray)

        assert not [title for title, _text in _notifications(tray) if "arrosage" in title]

    def test_the_log_viewer_never_shows_the_secret(self, tray, checkout, launched):
        her_daemon = _running(tray)
        _chat_window_lines(tray)

        her_daemon.signs(_chat_line("complete", "Il fait doux ce soir."))
        her_daemon.signs(_diary_line("status", "Writing diary entry..."))
        her_daemon.signs(daemon.STOPPING_FOR_NEW_CODE)
        # Her print landing after another thread's text on the same line.
        her_daemon.says(f"🎙️ heard{her_daemon.secret}{_diary_line('status', 'Saving...')}")
        # Two of her prints from two threads sharing one line.
        her_daemon.signs(f"{_diary_line('status', 'Saving...')}{her_daemon.secret}{_chat_line('busy', None)}")
        her_daemon.exit(0)
        _read_out(tray)

        assert not any(her_daemon.secret in seen for seen in tray.logs)
        assert f"{_diary_line('status', 'Writing diary entry...')}\n" in tray.logs
        assert f"{daemon.STOPPING_FOR_NEW_CODE}\n" in tray.logs


class _DaemonSavingHerDiary(_DaemonProcess):
    """Asked to stop, she prints her diary's progress, then her process
    ends once all she printed has been read."""

    def __init__(self, env, *, signed, forged, how):
        super().__init__(env)
        self._signed = signed
        self._forged = forged
        self._how = how

    def exit(self, code):
        if self.returncode is None:
            for line in self._signed:
                self.signs(line)
            for line in self._forged:
                _forged(self, line, self._how)
        super().exit(code)

    def poll(self):
        if self.returncode is not None:
            self.stdout.read_to_the_end.wait(timeout=5)
        return self.returncode


class TestTheDiaryDialog:

    @pytest.mark.parametrize("how", list(FORGERIES))
    def test_during_a_stop_only_her_signed_diary_lines_reach_it(
            self, tray, checkout, launched, monkeypatch, how):
        import desktop_app.app as app_mod

        handed = []
        dialog = MagicMock()
        dialog.process_log_line.side_effect = lambda line: handed.append(line.strip()) or True
        monkeypatch.setattr(app_mod, "DiaryUpdateDialog", lambda *args, **kwargs: dialog)
        signed = _diary_line("status", "Writing diary entry...")
        launched.make = lambda env: _DaemonSavingHerDiary(
            env,
            signed=[_chat_line("busy", None), signed],
            forged=[_diary_line("complete", True)],
            how=how,
        )
        _running(tray)
        _chat_window_lines(tray)

        tray.stop_daemon(show_diary_dialog=True)

        assert handed == [signed]
