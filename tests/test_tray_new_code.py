"""The tray restarts her on new code (`src/desktop_app/desktop_app.spec.md`,
"Restarting for New Code").

Run from a source checkout, the daemon runs the code the checkout held when
she started. A fix merged and pulled while she runs would look like it did
nothing. So the tray reads the checkout's commit, and when it moves asks the
daemon to stop once she is idle, then starts her again on the new code.

These tests run a real git repository standing in for the checkout.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time

import pytest

from test_tray_stop_in_progress import _notifications, tray  # noqa: F401

_REAL_POPEN = subprocess.Popen


# ── A checkout and a daemon ───────────────────────────────────────────


def _git(root, *args):
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True,
    )


class _Checkout:
    """A git repository laid out as the project is: the code under ``src``."""

    def __init__(self, root):
        from jarvis.utils.console import CONSOLE_TOKEN_ENV

        self.root = root
        self._n = 0
        _git(root, "init", "-q")
        # Her code reads the secret the tray names for each launch.
        reader = root / "src" / "jarvis" / "utils" / "console.py"
        reader.parent.mkdir(parents=True, exist_ok=True)
        reader.write_text(f'CONSOLE_TOKEN_ENV = "{CONSOLE_TOKEN_ENV}"\n', encoding="utf-8")
        self.commit("src/jarvis/core.py")

    def remove(self, path):
        self._n += 1
        _git(self.root, "rm", "-q", path)
        _git(self.root, "commit", "-q", "-m", f"change {self._n}")

    def commit(self, path):
        self._n += 1
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# version {self._n}\n", encoding="utf-8")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", f"change {self._n}")


class _Stdin:
    def __init__(self, process):
        self._process = process
        self.lines = []

    def write(self, text):
        self.lines.append(text)

    def flush(self):
        pass

    def close(self):
        self._process.exit(0)


class _Stdout:
    """What the daemon prints, read by the tray line by line; it ends
    when the process does."""

    def __init__(self):
        self._lines = queue.Queue()
        self.read_to_the_end = threading.Event()

    def put(self, line):
        self._lines.put(line)

    def readline(self):
        line = self._lines.get()
        if not line:
            self.read_to_the_end.set()
        return line


class _DaemonProcess:
    """A daemon subprocess. It stops when the tray stops it, the way the
    real one does, and otherwise only when a test says it exits."""

    def __init__(self, env=None):
        from jarvis.utils.console import CONSOLE_TOKEN_ENV

        self.stdin = _Stdin(self)
        self.stdout = _Stdout()
        self.pid = 4242
        self.returncode = None
        self.kills = 0
        # A process stuck in a driver call does not end when killed.
        self.ends_when_killed = True
        # The secret the tray named for this launch: her control lines
        # start with it.
        self.secret = (env or {}).get(CONSOLE_TOKEN_ENV, "")

    def says(self, line):
        """Console text, which anything she runs can have her print."""
        self.stdout.put(f"{line}\n")

    def signs(self, line):
        """One of her control lines, starting with this launch's secret."""
        self.says(f"{self.secret}{line}")

    def stops_for_the_new_code(self, code=0):
        """Nothing in hand: it says so, then its process ends."""
        from jarvis.daemon import STOPPING_FOR_NEW_CODE

        self.signs(STOPPING_FOR_NEW_CODE)
        self.exit(code)

    def exit(self, code):
        if self.returncode is None:
            self.returncode = code
            self.stdout.put("")

    def poll(self):
        return self.returncode

    def send_signal(self, _sig):
        self.exit(0)

    def kill(self):
        self.kills += 1
        if self.ends_when_killed:
            self.exit(-9)

    def terminate(self):
        self.exit(-15)

    def wait(self, timeout=None):
        if self.returncode is None and timeout is not None:
            raise subprocess.TimeoutExpired("jarvis.main", timeout)
        return self.returncode

    def asked_to_stop_when_idle(self):
        from jarvis.daemon import STOP_WHEN_IDLE_COMMAND

        return self.stdin.lines.count(f"{STOP_WHEN_IDLE_COMMAND}\n")


class _Launched(list):
    """The daemons launched, in order; ``others`` is every other command
    the tray ran, ``refusing`` makes the next daemon fail to start, and
    ``make`` builds the next one from the environment it is given."""

    def __init__(self):
        super().__init__()
        self.others = []
        self.refusing = False
        self.make = _DaemonProcess


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    import desktop_app.app as app_mod

    root = tmp_path / "checkout"
    root.mkdir()
    made = _Checkout(root)
    monkeypatch.setattr(app_mod, "_CHECKOUT_ROOT", root)
    return made


@pytest.fixture
def launched(monkeypatch):
    """Every daemon subprocess the tray launches. Anything else it runs,
    git included, runs for real."""
    import desktop_app.app as app_mod

    processes = _Launched()

    def popen(args, *rest, **kwargs):
        if "jarvis.main" in args:
            if processes.refusing:
                raise OSError("the interpreter cannot be started")
            process = processes.make(kwargs.get("env"))
            processes.append(process)
            return process
        processes.others.append(list(args))
        return _REAL_POPEN(args, *rest, **kwargs)

    monkeypatch.setattr(app_mod.subprocess, "Popen", popen)
    yield processes
    # The tray reads each daemon's console until it ends.
    for process in processes:
        process.exit(0)
        process.stdout.read_to_the_end.wait(timeout=5)


class _Clock:
    """The tray's clock, moved by the test. It starts far from zero, as a
    machine's monotonic clock does once it has run a while."""

    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, _seconds):
        pass


@pytest.fixture
def clock(tray, monkeypatch):
    import desktop_app.app as app_mod

    made = _Clock()
    monkeypatch.setattr(app_mod, "time", made)
    return made


def _setting(tmp_path, monkeypatch, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"restart_on_new_code": value}), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))


def _running(tray):
    tray.is_bundled = False
    tray.start_daemon()
    assert tray.is_listening
    return tray.daemon_process


def _read_out(tray):
    """Wait until the tray has read everything its daemons printed, and
    the log viewer has been handed it."""
    for reader in tray.log_reader_threads:
        reader.join(timeout=5)
    tray.app.processEvents()


def _restarted(tray):
    return [text for title, text in _notifications(tray) if "Restarted" in title]


def _unexpected(tray):
    return [text for _title, text in _notifications(tray) if "unexpectedly" in text]


# ── Seeing new code ───────────────────────────────────────────────────


class TestSeeingNewCode:

    def test_with_the_checkout_unchanged_nothing_is_asked(self, tray, checkout, launched):
        daemon = _running(tray)

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0

    def test_a_commit_asks_her_to_stop_once_she_is_idle(self, tray, checkout, launched):
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 1
        assert daemon.poll() is None
        assert tray.is_listening
        assert any(line.startswith("🔄") and "idle" in line for line in tray.logs)

    def test_she_is_asked_once_however_many_commits_land(self, tray, checkout, launched):
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")
        tray._check_for_new_code()
        checkout.commit("src/jarvis/core.py")
        tray._check_for_new_code()
        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 1

    def test_with_the_setting_off_nothing_is_asked(self, tray, checkout, launched, tmp_path, monkeypatch):
        _setting(tmp_path, monkeypatch, False)
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0

    def test_with_the_setting_on_she_is_asked(self, tray, checkout, launched, tmp_path, monkeypatch):
        _setting(tmp_path, monkeypatch, True)
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 1

    def test_outside_a_git_checkout_nothing_is_asked(self, tray, launched, tmp_path, monkeypatch):
        import desktop_app.app as app_mod

        monkeypatch.setattr(app_mod, "_CHECKOUT_ROOT", tmp_path)
        daemon = _running(tray)

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0
        assert tray.is_listening

    def test_without_git_nothing_is_asked(self, tray, checkout, launched, monkeypatch):
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")
        monkeypatch.setenv("PATH", "")

        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0
        assert tray.is_listening

    def test_a_bundled_build_never_checks(self, tray, checkout, launched):
        tray.is_bundled = True
        tray.start_daemon()
        checkout.commit("src/jarvis/core.py")
        launched.others.clear()

        tray._check_for_new_code()

        assert not any(line.startswith("🔄") for line in tray.logs)
        assert launched.others == []
        assert tray.is_listening

    @pytest.mark.parametrize("operation", ["rebase-merge", "rebase-apply", "MERGE_HEAD", "BISECT_LOG"])
    def test_while_git_is_in_the_middle_of_something_nothing_is_asked(
            self, tray, checkout, launched, operation):
        daemon = _running(tray)
        checkout.commit("src/jarvis/core.py")
        marker = checkout.root / ".git" / operation
        if "-" in operation:
            marker.mkdir()
        else:
            marker.write_text("0" * 40, encoding="utf-8")

        tray._check_for_new_code()
        assert daemon.asked_to_stop_when_idle() == 0

        if marker.is_dir():
            marker.rmdir()
        else:
            marker.unlink()
        tray._check_for_new_code()
        assert daemon.asked_to_stop_when_idle() == 1

    def test_code_that_does_not_read_the_secret_asks_for_a_relaunch_instead(self, tray, checkout, launched):
        """Her code from before the secret: this tray would follow none of
        her lines, so her replies would reach no window and her stop no
        restart."""
        daemon = _running(tray)
        checkout.remove("src/jarvis/utils/console.py")

        tray._check_for_new_code()
        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0
        (said,) = [text for title, text in _notifications(tray) if "New Code" in title]
        assert "relaunch" in said.lower()
        assert tray.is_listening

    def test_new_dependencies_ask_for_a_relaunch_instead(self, tray, checkout, launched):
        daemon = _running(tray)
        checkout.commit("requirements.txt")

        tray._check_for_new_code()
        tray._check_for_new_code()

        assert daemon.asked_to_stop_when_idle() == 0
        (said,) = [text for title, text in _notifications(tray) if "New Code" in title]
        assert "relaunch" in said.lower()
        assert tray.is_listening


# ── Starting her again ────────────────────────────────────────────────


class TestStartingHerAgain:

    def _asked(self, tray, checkout, path="src/jarvis/core.py"):
        daemon = _running(tray)
        checkout.commit(path)
        tray._check_for_new_code()
        assert daemon.asked_to_stop_when_idle() == 1
        return daemon

    def _ends(self, tray, daemon, *, says_why, code=0):
        if says_why:
            daemon.stops_for_the_new_code(code)
        else:
            daemon.exit(code)
        _read_out(tray)
        tray.check_daemon_status()

    def test_when_she_stops_for_it_she_is_started_again(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)

        self._ends(tray, daemon, says_why=True)

        assert len(launched) == 2
        assert tray.daemon_process is launched[1]
        assert tray.is_listening
        assert _restarted(tray)
        assert not _unexpected(tray)
        assert "crashed" not in tray.chat_window.statuses

    def test_an_error_code_as_she_ends_does_not_keep_her_down(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)

        self._ends(tray, daemon, says_why=True, code=3221225477)

        assert len(launched) == 2
        assert tray.is_listening
        assert _restarted(tray)
        assert not _unexpected(tray)

    def test_a_restart_that_cannot_start_her_shows_her_stopped(self, tray, checkout, launched):
        from jarvis.state import JarvisState, get_jarvis_state

        daemon = self._asked(tray, checkout)
        launched.refusing = True

        self._ends(tray, daemon, says_why=True)

        assert not tray.is_listening
        assert tray.toggle_action.text() == "▶️ Start Listening"
        assert not tray.quick_stop_action.isEnabled()
        assert get_jarvis_state().state == JarvisState.ASLEEP
        assert not _restarted(tray)

    def test_once_she_is_started_again_her_new_console_is_read(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)
        daemon.stops_for_the_new_code()
        tray.check_daemon_status()
        assert tray.daemon_process is launched[1]

        launched[1].says("🎙️ listening on the new code")
        launched[1].exit(0)
        _read_out(tray)

        assert any("new code" in line for line in tray.logs if line.startswith("🎙️"))

    def test_the_new_daemon_reads_the_commit_afresh(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)
        self._ends(tray, daemon, says_why=True)

        tray._check_for_new_code()
        assert launched[1].asked_to_stop_when_idle() == 0

        checkout.commit("src/jarvis/core.py")
        tray._check_for_new_code()
        assert launched[1].asked_to_stop_when_idle() == 1

    @pytest.mark.parametrize("code", [0, 1])
    def test_an_end_she_did_not_announce_is_reported_and_not_restarted(self, tray, checkout, launched, code):
        daemon = self._asked(tray, checkout)

        self._ends(tray, daemon, says_why=False, code=code)

        assert len(launched) == 1
        assert not tray.is_listening
        assert _unexpected(tray)
        assert not _restarted(tray)

    def test_the_line_without_this_launchs_secret_is_not_her_announcement(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)
        # As a tool's error could print it, on a line of its own.
        daemon.says(_stopping_line())
        daemon.exit(0)
        _read_out(tray)
        tray.check_daemon_status()

        assert len(launched) == 1
        assert not tray.is_listening
        assert _unexpected(tray)
        assert not _restarted(tray)

    def test_without_the_request_her_saying_it_restarts_nothing(self, tray, checkout, launched):
        daemon = _running(tray)

        self._ends(tray, daemon, says_why=True)

        assert len(launched) == 1
        assert not tray.is_listening
        assert _unexpected(tray)

    def test_a_stop_he_asks_for_while_she_waits_is_a_stop(self, tray, checkout, launched):
        self._asked(tray, checkout)

        tray.stop_daemon(show_diary_dialog=False)
        _read_out(tray)
        tray.check_daemon_status()

        assert len(launched) == 1
        assert not tray.is_listening
        assert not _restarted(tray)

    def test_a_stop_he_asks_for_as_she_goes_is_a_stop(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout)
        daemon.signs(_stopping_line())

        tray.stop_daemon(show_diary_dialog=False)
        _read_out(tray)
        tray.check_daemon_status()

        assert len(launched) == 1
        assert not tray.is_listening
        assert not _restarted(tray)

    def test_after_his_stop_a_daemon_he_starts_that_ends_is_reported(self, tray, checkout, launched):
        self._asked(tray, checkout)
        tray.stop_daemon(show_diary_dialog=False)

        daemon = _running(tray)
        self._ends(tray, daemon, says_why=False)

        assert len(launched) == 2
        assert not tray.is_listening
        assert _unexpected(tray)
        assert not _restarted(tray)

    def test_new_code_in_the_app_itself_asks_for_a_relaunch(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout, path="src/desktop_app/window.py")

        self._ends(tray, daemon, says_why=True)

        (said,) = _restarted(tray)
        assert "relaunch" in said.lower()

    def test_new_code_in_her_alone_asks_for_nothing_more(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout, path="src/jarvis/core.py")

        self._ends(tray, daemon, says_why=True)

        (said,) = _restarted(tray)
        assert "relaunch" not in said.lower()

    def test_the_app_changed_before_she_last_started_still_asks_for_a_relaunch(self, tray, checkout, launched):
        daemon = self._asked(tray, checkout, path="src/desktop_app/window.py")
        self._ends(tray, daemon, says_why=True)

        checkout.commit("src/jarvis/core.py")
        tray._check_for_new_code()
        self._ends(tray, launched[1], says_why=True)

        assert len(launched) == 3
        assert all("relaunch" in said.lower() for said in _restarted(tray))
        assert len(_restarted(tray)) == 2


class TestWhenSheDoesNotEnd:
    """She said she is stopping for the new code and her process goes on:
    a teardown that hangs would leave her deaf, with no word of it."""

    _asked = TestStartingHerAgain._asked

    def _prints(self, tray, daemon, line, *, signed=False):
        """Her console prints the line and the tray has read it; her
        process has not ended."""
        (daemon.signs if signed else daemon.says)(line)
        deadline = time.monotonic() + 5
        while not any(line in seen for seen in tray.logs):
            assert time.monotonic() < deadline, "the tray never read the line"
            tray.app.processEvents()
            time.sleep(0.01)

    def _announces(self, tray, daemon):
        self._prints(tray, daemon, _stopping_line(), signed=True)

    @staticmethod
    def _her_time():
        import desktop_app.app as app_mod

        return app_mod.NEW_CODE_STOP_WAIT_SECONDS

    @staticmethod
    def _warnings(tray, words):
        return [line for line in tray.logs if line.startswith("⚠️") and words in line]

    def test_once_she_announced_she_has_her_time_to_end(self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        self._announces(tray, daemon)

        clock.now += self._her_time() - 1
        tray.check_daemon_status()

        assert daemon.kills == 0
        assert len(launched) == 1
        assert tray.is_listening

    def test_still_running_past_her_time_she_is_killed_and_started_again(
            self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        self._announces(tray, daemon)

        clock.now += self._her_time() + 1
        tray.check_daemon_status()
        tray.check_daemon_status()

        assert daemon.kills == 1
        assert len(launched) == 2
        assert tray.daemon_process is launched[1]
        assert launched[1].kills == 0
        assert tray.is_listening
        assert _restarted(tray)
        assert not _unexpected(tray)
        assert "crashed" not in tray.chat_window.statuses
        assert len(self._warnings(tray, "new code")) == 1

    def test_her_time_counts_from_her_announcement_not_from_the_request(
            self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        # Long before her moment comes.
        clock.now += self._her_time() * 2
        tray.check_daemon_status()
        self._announces(tray, daemon)

        tray.check_daemon_status()

        assert daemon.kills == 0
        assert len(launched) == 1

    def test_asked_and_not_yet_announced_she_is_never_killed(self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)

        clock.now += self._her_time() * 10
        tray.check_daemon_status()

        assert daemon.kills == 0
        assert daemon.poll() is None
        assert tray.is_listening

    def test_the_line_printed_before_she_was_asked_is_not_her_announcement(
            self, tray, checkout, launched, clock):
        daemon = _running(tray)
        self._announces(tray, daemon)
        checkout.commit("src/jarvis/core.py")
        tray._check_for_new_code()
        assert daemon.asked_to_stop_when_idle() == 1

        clock.now += self._her_time() + 1
        tray.check_daemon_status()

        assert daemon.kills == 0
        assert len(launched) == 1

    def test_the_line_without_this_launchs_secret_never_has_her_killed(
            self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        self._prints(tray, daemon, _stopping_line())

        clock.now += self._her_time() + 1
        tray.check_daemon_status()

        assert daemon.kills == 0
        assert tray.is_listening

    def test_a_line_that_only_contains_it_is_not_her_announcement(
            self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        # A line of hers, after the secret, where it is not at the start.
        self._prints(tray, daemon, f"  {_stopping_line()}", signed=True)

        clock.now += self._her_time() + 1
        tray.check_daemon_status()
        assert daemon.kills == 0

        daemon.exit(0)
        _read_out(tray)
        tray.check_daemon_status()
        assert len(launched) == 1
        assert _unexpected(tray)

    def test_one_that_does_not_end_when_killed_is_killed_once_and_said(
            self, tray, checkout, launched, clock):
        daemon = self._asked(tray, checkout)
        daemon.ends_when_killed = False
        self._announces(tray, daemon)

        clock.now += self._her_time() + 1
        for _ in range(3):
            tray.check_daemon_status()
            clock.now += 2

        assert daemon.kills == 1
        assert len(self._warnings(tray, "could not be ended")) == 1
        assert len([title for title, _text in _notifications(tray) if "Not Responding" in title]) == 1
        assert len(launched) == 1

        # Her process goes at last: she is started again.
        daemon.exit(-9)
        _read_out(tray)
        tray.check_daemon_status()
        assert len(launched) == 2
        assert tray.is_listening
        assert _restarted(tray)


def _stopping_line():
    from jarvis.daemon import STOPPING_FOR_NEW_CODE

    return STOPPING_FOR_NEW_CODE


@pytest.mark.skipif(sys.platform != "win32", reason="the console window is a Windows matter")
def test_git_runs_without_a_console_window(tray, checkout, launched, monkeypatch):
    import desktop_app.app as app_mod

    seen = []

    def popen(args, *rest, **kwargs):
        if "jarvis.main" not in args:
            seen.append(kwargs.get("creationflags", 0))
        return launched_popen(args, *rest, **kwargs)

    launched_popen = app_mod.subprocess.Popen
    monkeypatch.setattr(app_mod.subprocess, "Popen", popen)
    _running(tray)

    tray._check_for_new_code()

    assert seen
    assert all(flags & subprocess.CREATE_NO_WINDOW for flags in seen)
