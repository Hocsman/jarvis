"""Asked to, the daemon stops itself for new code once nothing is in hand
(`src/desktop_app/desktop_app.spec.md`, "Restarting for New Code").

The tray sees a new commit in the checkout and asks; the daemon picks the
moment. It goes only once nothing has been in hand for a while: no question
being collected or answered, nothing said or dictated, no typed query, no
Claude Code job, no routine, no question of hers waiting for his answer, and
nothing heard. Anything else starts the count again, so she does not go while
he talks in the room. Going, she stops the usual way, with her diary.
"""

from __future__ import annotations

import threading

import pytest

from jarvis import daemon
from jarvis.state import JarvisState, get_jarvis_state

QUIET = daemon.IDLE_STOP_QUIET_SECONDS
T0 = 1_000_000.0


class _Listener:
    """The voice listener, as far as the daemon reads it."""

    def __init__(self):
        self.last_words_heard_at = 0.0
        self.hearing_now = False


class _Runner:
    """The routine runner: ``running`` is a routine in flight."""

    def __init__(self):
        self.running = False
        self.asked = 0

    def busy(self):
        self.asked += 1
        return self.running


class _Pending:
    def __init__(self, *, expired=False):
        self._expired = expired

    def has_expired(self):
        return self._expired


class _DialogueMemory:
    """The dialogue memory, as far as the daemon reads it."""

    def __init__(self):
        self.pending = None

    def peek_pending(self):
        return self.pending

    def take_pending(self):
        held, self.pending = self.pending, None
        return held


@pytest.fixture
def her(monkeypatch):
    """A daemon running, with nothing in hand and nobody having asked."""
    from jarvis.projets import delegation

    monkeypatch.setattr(daemon, "_global_stop_requested", False)
    monkeypatch.setattr(daemon, "_global_skip_shutdown_diary_update", False)
    monkeypatch.setattr(daemon, "_STOP_WHEN_IDLE", daemon._StopWhenIdle())
    listener, runner, memory = _Listener(), _Runner(), _DialogueMemory()
    monkeypatch.setattr(daemon, "_global_listener", listener)
    monkeypatch.setattr(daemon, "_global_routine_runner", runner)
    monkeypatch.setattr(daemon, "_global_dialogue_memory", memory)
    job = {"running": None}
    monkeypatch.setattr(delegation.DELEGATIONS, "running", lambda: job["running"])
    state = get_jarvis_state()
    before = state.state
    state.set_state(JarvisState.IDLE)
    yield type("Her", (), {
        "listener": listener, "runner": runner, "memory": memory, "job": job,
    })
    state.set_state(before)


def _ask():
    assert daemon.handle_stop_when_idle_stdin_line(daemon.STOP_WHEN_IDLE_COMMAND)


def _stopped():
    return daemon.is_stop_requested()


def _wait_out(start, *, until):
    """The daemon's loop, once a second from ``start`` up to ``until``."""
    t = start
    while t <= until and not _stopped():
        daemon.stop_if_idle(t)
        t += 1.0


class TestNobodyAsked:

    def test_with_nothing_asked_she_never_stops_for_new_code(self, her):
        _wait_out(T0, until=T0 + 3 * QUIET)

        assert not _stopped()

    def test_with_nothing_asked_nothing_in_hand_is_looked_at(self, her):
        _wait_out(T0, until=T0 + 3 * QUIET)

        assert her.runner.asked == 0

    def test_other_lines_on_her_stdin_are_not_the_request(self, her):
        for line in ("SHUTDOWN", "STOP_WHEN_IDLE_LATER", "", "__CHAT_CANCEL__"):
            assert not daemon.handle_stop_when_idle_stdin_line(line)

        _wait_out(T0, until=T0 + 3 * QUIET)

        assert not _stopped()


class TestAsked:

    def test_she_stops_once_nothing_has_been_in_hand_for_the_quiet_time(self, her, capsys):
        _ask()

        _wait_out(T0, until=T0 + QUIET - 1)
        assert not _stopped()

        daemon.stop_if_idle(T0 + QUIET)
        assert _stopped()
        assert "🔄" in capsys.readouterr().out

    def test_she_stops_with_her_diary(self, her):
        _ask()

        _wait_out(T0, until=T0 + QUIET)

        assert _stopped()
        assert not daemon.is_shutdown_diary_update_skipped()

    @pytest.mark.parametrize("busy", [
        JarvisState.LISTENING,
        JarvisState.THINKING,
        JarvisState.SPEAKING,
        JarvisState.DICTATING,
        JarvisState.DICTATION_PROCESSING,
    ])
    def test_while_she_is_busy_she_stays_and_the_count_starts_again_after(self, her, busy):
        _ask()
        _wait_out(T0, until=T0 + QUIET - 1)

        get_jarvis_state().set_state(busy)
        _wait_out(T0 + QUIET, until=T0 + 4 * QUIET)
        assert not _stopped()

        get_jarvis_state().set_state(JarvisState.IDLE)
        back = T0 + 4 * QUIET + 1
        _wait_out(back, until=back + QUIET - 1)
        assert not _stopped()
        daemon.stop_if_idle(back + QUIET)
        assert _stopped()

    def test_a_query_being_answered_holds_her(self, her):
        _ask()
        daemon._chat_query_lock.acquire()
        try:
            _wait_out(T0, until=T0 + 3 * QUIET)
            assert not _stopped()
        finally:
            daemon._chat_query_lock.release()

        _wait_out(T0 + 3 * QUIET + 1, until=T0 + 4 * QUIET)
        assert not _stopped()
        _wait_out(T0 + 4 * QUIET + 1, until=T0 + 4 * QUIET + 1)
        assert _stopped()

    def test_a_claude_code_job_holds_her(self, her):
        _ask()
        her.job["running"] = object()

        _wait_out(T0, until=T0 + 3 * QUIET)
        assert not _stopped()

        her.job["running"] = None
        _wait_out(T0 + 3 * QUIET + 1, until=T0 + 4 * QUIET + 1)
        assert _stopped()

    def test_a_routine_in_flight_holds_her(self, her):
        _ask()
        her.runner.running = True

        _wait_out(T0, until=T0 + 3 * QUIET)
        assert not _stopped()

        her.runner.running = False
        _wait_out(T0 + 3 * QUIET + 1, until=T0 + 4 * QUIET + 1)
        assert _stopped()

    def test_a_question_of_hers_waiting_for_his_answer_holds_her(self, her):
        _ask()
        her.memory.pending = _Pending()

        _wait_out(T0, until=T0 + 3 * QUIET)
        assert not _stopped()

        her.memory.pending = None
        _wait_out(T0 + 3 * QUIET + 1, until=T0 + 4 * QUIET + 1)
        assert _stopped()

    def test_a_question_whose_time_ran_out_does_not_hold_her(self, her):
        _ask()
        her.memory.pending = _Pending(expired=True)

        _wait_out(T0, until=T0 + QUIET)

        assert _stopped()

    def test_words_heard_start_the_count_again(self, her):
        _ask()
        _wait_out(T0, until=T0 + QUIET - 10)

        her.listener.last_words_heard_at = T0 + QUIET - 10
        _wait_out(T0 + QUIET - 9, until=T0 + 2 * QUIET - 11)
        assert not _stopped()

        daemon.stop_if_idle(T0 + 2 * QUIET - 10)
        assert _stopped()

    def test_words_being_heard_or_read_put_the_stop_off_without_starting_the_count_again(self, her):
        _ask()
        _wait_out(T0, until=T0 + QUIET - 1)

        her.listener.hearing_now = True
        _wait_out(T0 + QUIET, until=T0 + QUIET + 5)
        assert not _stopped()

        her.listener.hearing_now = False
        daemon.stop_if_idle(T0 + QUIET + 6)
        assert _stopped()

    def test_a_listener_that_cannot_be_read_keeps_her_running(self, her, monkeypatch):
        class _Broken:
            @property
            def hearing_now(self):
                raise RuntimeError("unreadable")

            last_words_heard_at = 0.0

        monkeypatch.setattr(daemon, "_global_listener", _Broken())
        _ask()

        _wait_out(T0, until=T0 + 3 * QUIET)

        assert not _stopped()

    def test_the_listener_is_hearing_while_an_utterance_is_read(self, her):
        import time
        from unittest.mock import patch

        from test_hot_window_input import _create_listener, _level, _whisper_hears

        listener, _tts = _create_listener()
        assert not listener.hearing_now
        seen = []
        handle = listener._process_transcript

        def handling(*args, **kwargs):
            seen.append(listener.hearing_now)
            return handle(*args, **kwargs)

        listener._process_transcript = handling
        with patch("builtins.print"):
            _whisper_hears(listener, "did you see the game last night",
                           started=time.time() - 2.0, level=_level(listener, 3.0))

        assert seen == [True]
        assert not listener.hearing_now

    def test_without_a_listener_the_rest_still_decides(self, her, monkeypatch):
        monkeypatch.setattr(daemon, "_global_listener", None)
        _ask()

        _wait_out(T0, until=T0 + QUIET)

        assert _stopped()

    def test_a_check_that_fails_keeps_her_running(self, her, monkeypatch):
        class _Broken:
            def busy(self):
                raise RuntimeError("unreadable")

        monkeypatch.setattr(daemon, "_global_routine_runner", _Broken())
        _ask()

        _wait_out(T0, until=T0 + 3 * QUIET)

        assert not _stopped()

    def test_words_the_listener_hears_hold_her_though_they_were_not_for_her(self, her, monkeypatch):
        from unittest.mock import patch

        from test_hot_window_input import _create_listener

        listener, _tts = _create_listener()
        assert listener.last_words_heard_at == 0.0
        monkeypatch.setattr(daemon, "_global_listener", listener)
        _ask()
        _wait_out(T0, until=T0 + QUIET - 10)

        with patch("builtins.print"):
            listener._process_transcript(
                "did you see the game last night", utterance_energy=0.01,
                utterance_end_time=T0 + QUIET - 10,
            )
        _wait_out(T0 + QUIET - 9, until=T0 + 2 * QUIET - 11)

        assert listener.last_words_heard_at == T0 + QUIET - 10
        assert not _stopped()

    def test_the_request_can_arrive_from_another_thread(self, her):
        asker = threading.Thread(target=_ask)
        asker.start()
        asker.join()

        _wait_out(T0, until=T0 + QUIET)

        assert _stopped()
