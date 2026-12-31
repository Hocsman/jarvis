"""
Tests for voice listening state manager.

These tests verify the state transitions, timer-based hot window management,
and query collection behavior.
"""

import time
import threading
import pytest
from unittest.mock import patch, MagicMock

from jarvis.listening.state_manager import StateManager, ListeningState


class TestStateTransitions:
    """Tests for basic state transitions."""

    def test_initial_state_is_wake_word(self):
        """State manager starts in WAKE_WORD state."""
        sm = StateManager()
        assert sm.get_state() == ListeningState.WAKE_WORD

    def test_start_collection_changes_state(self):
        """Starting collection changes state to COLLECTING."""
        sm = StateManager()
        sm.start_collection("hello")
        assert sm.get_state() == ListeningState.COLLECTING

    def test_clear_collection_returns_to_wake_word(self):
        """Clearing collection returns to WAKE_WORD state."""
        sm = StateManager()
        sm.start_collection("hello")
        sm.clear_collection()
        assert sm.get_state() == ListeningState.WAKE_WORD

    def test_is_collecting_helper(self):
        """is_collecting() accurately reflects state."""
        sm = StateManager()
        assert sm.is_collecting() is False
        sm.start_collection("test")
        assert sm.is_collecting() is True
        sm.clear_collection()
        assert sm.is_collecting() is False

    def test_is_hot_window_active_helper(self):
        """is_hot_window_active() accurately reflects state."""
        sm = StateManager()
        assert sm.is_hot_window_active() is False
        # Force hot window state for testing
        sm._state = ListeningState.HOT_WINDOW
        assert sm.is_hot_window_active() is True


class TestQueryCollection:
    """Tests for query collection functionality."""

    def test_start_collection_stores_initial_text(self):
        """Starting collection stores initial text."""
        sm = StateManager()
        sm.start_collection("hello world")
        assert sm.get_pending_query() == "hello world"

    def test_add_to_collection_appends_text(self):
        """Adding to collection appends text."""
        sm = StateManager()
        sm.start_collection("hello")
        sm.add_to_collection("world")
        assert sm.get_pending_query() == "hello world"

    def test_add_to_collection_only_works_when_collecting(self):
        """Adding to collection only works in COLLECTING state."""
        sm = StateManager()
        sm.add_to_collection("ignored")
        assert sm.get_pending_query() == ""

    def test_clear_collection_returns_query(self):
        """Clearing collection returns the accumulated query."""
        sm = StateManager()
        sm.start_collection("hello")
        sm.add_to_collection("world")
        query = sm.clear_collection()
        assert query == "hello world"
        assert sm.get_pending_query() == ""

    def test_silence_timeout_triggers_collection_complete(self):
        """Collection times out after silence period."""
        sm = StateManager(voice_collect_seconds=0.05)  # 50ms timeout
        sm.start_collection("test")

        # Initially no timeout
        assert sm.check_collection_timeout() is False

        # Wait for timeout
        time.sleep(0.06)
        assert sm.check_collection_timeout() is True

    def test_max_duration_timeout(self):
        """Collection times out after max duration."""
        sm = StateManager(max_collect_seconds=0.05)  # 50ms max
        sm.start_collection("test")

        # Keep adding to prevent silence timeout
        for _ in range(3):
            time.sleep(0.02)
            sm.add_to_collection("more")

        assert sm.check_collection_timeout() is True

    def test_his_silence_is_not_over_while_an_utterance_is_open(self):
        sm = StateManager(voice_collect_seconds=1.0)
        sm.start_collection("test", heard_at=100.0)

        assert sm.check_collection_timeout(101.5, voice_going_on=True) is False
        assert sm.check_collection_timeout(101.6) is True

    def test_the_longest_collection_ends_while_an_utterance_is_open(self):
        sm = StateManager(voice_collect_seconds=1.0, max_collect_seconds=5.0)
        sm.start_collection("test", heard_at=100.0)
        sm.add_to_collection("more", heard_at=103.0)

        assert sm.check_collection_timeout(105.0, voice_going_on=True) is True

    def test_his_silence_is_held_once_per_question(self):
        sm = StateManager(voice_collect_seconds=1.0)
        sm.start_collection("test", heard_at=100.0)
        assert sm.check_collection_timeout(101.5, voice_going_on=True) is False
        sm.add_to_collection("more", heard_at=102.0)

        assert sm.check_collection_timeout(103.5, voice_going_on=True) is True

    def test_a_hold_lasts_while_the_utterance_is_open(self):
        sm = StateManager(voice_collect_seconds=1.0)
        sm.start_collection("test", heard_at=100.0)

        assert sm.check_collection_timeout(101.5, voice_going_on=True) is False
        assert sm.check_collection_timeout(104.0, voice_going_on=True) is False
        assert sm.check_collection_timeout(104.1) is True

    def test_the_next_question_is_held_again(self):
        sm = StateManager(voice_collect_seconds=1.0)
        sm.start_collection("test", heard_at=100.0)
        assert sm.check_collection_timeout(101.5, voice_going_on=True) is False
        assert sm.check_collection_timeout(101.6) is True
        sm.clear_collection()
        sm.start_collection("next", heard_at=200.0)

        assert sm.check_collection_timeout(201.5, voice_going_on=True) is False


class TestTheWaitForHisQuestion:
    """Her name said alone opens a question with nothing in it yet. He is
    given longer to begin it than the silence that ends one he has asked."""

    @staticmethod
    def _called(**timings):
        """She waits for his question, his call having ended at 100.0."""
        sm = StateManager(**{"voice_collect_seconds": 1.0, "question_wait_seconds": 5.0,
                             **timings})
        sm.start_collection("", heard_at=100.0)
        return sm

    def test_it_outlasts_his_usual_silence(self):
        sm = self._called()

        assert sm.check_collection_timeout(104.9) is False
        assert sm.check_collection_timeout(105.0) is True

    def test_once_he_has_asked_his_usual_silence_ends_his_question(self):
        sm = self._called()
        sm.add_to_collection("quelle heure est-il", heard_at=103.0)

        assert sm.check_collection_timeout(103.9) is False
        assert sm.check_collection_timeout(104.0) is True

    def test_punctuation_is_still_nothing(self):
        """Whisper writes it out of the quiet: he has yet to begin."""
        sm = self._called()
        sm.add_to_collection("...", heard_at=101.0)

        assert sm.check_collection_timeout(105.9) is False
        assert sm.check_collection_timeout(106.0) is True

    def test_a_question_begun_just_before_it_ends_is_heard_out(self):
        sm = self._called()

        assert sm.check_collection_timeout(105.0, voice_going_on=True) is False
        sm.add_to_collection("quelle heure est-il", heard_at=107.0)
        assert sm.check_collection_timeout(107.9) is False
        assert sm.check_collection_timeout(108.0) is True

    def test_it_is_never_shorter_than_his_usual_silence(self):
        sm = self._called(voice_collect_seconds=8.0)

        assert sm.check_collection_timeout(107.9) is False
        assert sm.check_collection_timeout(108.0) is True

    def test_the_longest_collection_ends_it(self):
        sm = self._called(max_collect_seconds=3.0)

        assert sm.check_collection_timeout(102.9) is False
        assert sm.check_collection_timeout(103.0) is True


class TestHotWindowActivation:
    """Tests for hot window activation timer."""

    def test_schedule_hot_window_activation(self):
        """Hot window activates after echo tolerance delay."""
        sm = StateManager(echo_tolerance=0.05, hot_window_seconds=1.0)

        # Patch print to avoid test output
        with patch('builtins.print'):
            sm.schedule_hot_window_activation()

            # Not active immediately
            assert sm.is_hot_window_active() is False

            # Wait for activation
            time.sleep(0.1)
            assert sm.is_hot_window_active() is True

        sm.stop()

    def test_cancel_hot_window_activation(self):
        """Can cancel pending hot window activation."""
        sm = StateManager(echo_tolerance=0.1, hot_window_seconds=1.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()

            # Cancel before activation
            time.sleep(0.02)
            sm.cancel_hot_window_activation()

            # Wait past activation time
            time.sleep(0.15)
            assert sm.is_hot_window_active() is False

        sm.stop()

    def test_hot_window_not_activated_during_collection(self):
        """Hot window doesn't activate if already collecting."""
        sm = StateManager(echo_tolerance=0.05, hot_window_seconds=1.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()

            # Start collection before activation
            time.sleep(0.02)
            sm.start_collection("new query")

            # Wait past activation time
            time.sleep(0.1)

            # Should still be in COLLECTING, not HOT_WINDOW
            assert sm.get_state() == ListeningState.COLLECTING

        sm.stop()

    @pytest.mark.parametrize("window, wait", [(0.1, 30.0), (30.0, 0.1)],
                             ids=["longer-wait", "longer-window"])
    def test_hot_window_takes_the_place_of_the_wait_for_a_question(self, window, wait):
        """With nothing collected yet there is nothing to overwrite: the
        hot window opens, and lasts as long as the longer of the two."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=window,
                          voice_collect_seconds=0.05, question_wait_seconds=wait)

        with patch('builtins.print'):
            sm.start_collection("")
            sm.schedule_hot_window_activation()

            assert TestHotWindowExpiry._wait_for_state(sm, True), "hot window never activated"
            TestHotWindowExpiry._stay_active(sm, 0.3)

        sm.stop()


class TestHotWindowExpiry:
    """Tests for hot window expiry timer.

    The waits poll instead of sleeping a fixed slice of a tiny window:
    on a loaded runner a timer thread can wake tens of milliseconds
    late and a fixed sleep can overshoot, and the assertion then
    measures the scheduler instead of the state machine.
    """

    @staticmethod
    def _wait_for_state(sm, active: bool, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if sm.is_hot_window_active() is active:
                return True
            time.sleep(0.01)
        return False

    @staticmethod
    def _stay_active(sm, duration: float) -> None:
        """Assert the window is active throughout ``duration``."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            assert sm.is_hot_window_active() is True
            time.sleep(0.01)

    def test_hot_window_expires_after_duration(self):
        """Hot window expires after configured duration."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=0.30)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()

            assert self._wait_for_state(sm, True), "hot window never activated"
            assert self._wait_for_state(sm, False), "hot window never expired"
            assert sm.get_state() == ListeningState.WAKE_WORD

        sm.stop()

    def test_manual_expire_hot_window(self):
        """Can manually expire hot window."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=10.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            assert self._wait_for_state(sm, True), "hot window never activated"

            sm.expire_hot_window()
            assert sm.is_hot_window_active() is False

        sm.stop()

    def test_check_hot_window_expiry_fallback(self):
        """check_hot_window_expiry provides synchronous expiry check."""
        sm = StateManager(echo_tolerance=0.0, hot_window_seconds=0.05)

        with patch('builtins.print'):
            # Manually set hot window state
            sm._state = ListeningState.HOT_WINDOW
            sm._hot_window_start_time = time.time()

            # Not expired yet
            assert sm.check_hot_window_expiry() is False

            # Wait for expiry
            time.sleep(0.06)
            assert sm.check_hot_window_expiry() is True
            assert sm.get_state() == ListeningState.WAKE_WORD


class TestTimestampBasedHotWindowDetection:
    """Tests for timestamp-based hot window detection.

    Instead of capturing a mutable boolean at VAD onset (which gets cleared
    by timer-based expiry before Whisper finishes), we compare the utterance
    start time against the hot window's time span. This eliminates race
    conditions between the expiry timer and Whisper transcription."""

    def test_speech_during_active_window_detected(self):
        """Speech starting while hot window is active returns True."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=3.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            assert sm.is_hot_window_active() is True

            # Speech starts now, during active window
            speech_start = time.time()
            assert sm.was_speech_during_hot_window(speech_start) is True

        sm.stop()

    def test_speech_before_window_not_detected(self):
        """Speech starting before the hot window span returns False."""
        sm = StateManager(echo_tolerance=0.5, hot_window_seconds=3.0)

        # Speech started before any window was scheduled
        old_time = time.time() - 10.0
        assert sm.was_speech_during_hot_window(old_time) is False
        sm.stop()

    def test_speech_during_pending_activation_detected(self):
        """Speech starting during echo_tolerance delay (pending) returns True."""
        sm = StateManager(echo_tolerance=1.0, hot_window_seconds=3.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            # State is still WAKE_WORD, but activation timer is pending
            assert sm.get_state() == ListeningState.WAKE_WORD

            speech_start = time.time()
            assert sm.was_speech_during_hot_window(speech_start) is True

        sm.stop()

    def test_speech_after_expiry_not_detected(self):
        """Speech starting after hot window expired returns False."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=0.05)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            assert sm.is_hot_window_active() is True

            # Wait for expiry
            time.sleep(0.08)
            assert sm.is_hot_window_active() is False

            # Speech starts AFTER expiry
            speech_start = time.time()
            assert sm.was_speech_during_hot_window(speech_start) is False

        sm.stop()

    def test_speech_during_window_detected_after_expiry(self):
        """Speech that STARTED during window is detected even after expiry.

        This is the core fix: Whisper takes time to transcribe, so the
        transcript arrives after the window expired. But the speech started
        during the window, so it should be treated as hot window input.
        """
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=0.08)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            assert sm.is_hot_window_active() is True

            # Speech starts during active window
            speech_start = time.time()

            # Window expires while "Whisper is transcribing"
            time.sleep(0.10)
            assert sm.is_hot_window_active() is False

            # Transcript arrives — but speech_start was during the window
            assert sm.was_speech_during_hot_window(speech_start) is True

        sm.stop()

    def test_no_timestamp_falls_back_to_current_state(self):
        """When utterance_start_time is 0, falls back to current state."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=3.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            assert sm.was_speech_during_hot_window(0.0) is True

        sm.stop()

    def test_no_timestamp_after_expiry_returns_false(self):
        """When utterance_start_time is 0 and window expired, returns False."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=0.05)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            time.sleep(0.08)
            assert sm.was_speech_during_hot_window(0.0) is False

        sm.stop()

    def test_new_window_resets_old_span(self):
        """A new hot window span doesn't match speech from before it."""
        sm = StateManager(echo_tolerance=0.02, hot_window_seconds=0.05)

        with patch('builtins.print'):
            # First window
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            time.sleep(0.08)
            assert sm.is_hot_window_active() is False

            # Speech between windows
            between_speech = time.time()

            # Second window
            time.sleep(0.05)
            sm.schedule_hot_window_activation()
            time.sleep(0.04)
            assert sm.is_hot_window_active() is True

            # Wait for second window to expire
            time.sleep(0.08)
            assert sm.is_hot_window_active() is False

            # Speech from between windows should NOT match the second window's span
            assert sm.was_speech_during_hot_window(between_speech) is False

        sm.stop()


class TestStopBehavior:
    """Tests for state manager stop behavior."""

    def test_stop_cancels_all_timers(self):
        """Stopping state manager cancels all pending timers."""
        sm = StateManager(echo_tolerance=1.0, hot_window_seconds=1.0)

        with patch('builtins.print'):
            sm.schedule_hot_window_activation()

            # Verify timer is scheduled
            assert sm._hot_window_activation_timer is not None

            sm.stop()

            # Timer should be cancelled
            assert sm._hot_window_activation_timer is None
            assert sm._should_stop is True

    def test_stop_resets_state(self):
        """Stopping state manager resets to WAKE_WORD."""
        sm = StateManager()
        sm._state = ListeningState.HOT_WINDOW

        sm.stop()
        assert sm.get_state() == ListeningState.WAKE_WORD


class TestThreadSafety:
    """Tests for thread safety of state operations."""

    def test_concurrent_state_access(self):
        """State operations are thread-safe."""
        sm = StateManager(voice_collect_seconds=10.0)
        errors = []

        def reader():
            for _ in range(100):
                try:
                    _ = sm.get_state()
                    _ = sm.is_collecting()
                    _ = sm.get_pending_query()
                except Exception as e:
                    errors.append(e)

        def writer():
            for i in range(100):
                try:
                    if i % 2 == 0:
                        sm.start_collection(f"test {i}")
                    else:
                        sm.clear_collection()
                except Exception as e:
                    errors.append(e)

        threads = [
            threading.Thread(target=reader),
            threading.Thread(target=reader),
            threading.Thread(target=writer),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety errors: {errors}"
        sm.stop()
