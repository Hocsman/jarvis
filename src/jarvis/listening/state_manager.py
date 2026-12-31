"""State management for listening modes (wake word, collection, hot window)."""

import time
import threading
from typing import Callable, Optional
from enum import Enum
from datetime import datetime

from ..debug import debug_log
from ..state import JarvisState, get_jarvis_state


class ListeningState(Enum):
    """Possible listening states."""
    WAKE_WORD = "wake_word"      # Waiting for wake word
    COLLECTING = "collecting"    # Accumulating query text
    HOT_WINDOW = "hot_window"    # Listening without wake word after TTS


def holds_words(text: str) -> bool:
    """Whether *text* holds a letter or digit, in any script. Without one
    there is nothing to answer: her name alone, once it is taken out, and at
    most the punctuation Whisper makes out of the quiet after it."""
    return any(ch.isalnum() for ch in text)


class StateManager:
    """Manages listening state transitions and timing."""

    def __init__(self, hot_window_seconds: float = 3.0, echo_tolerance: float = 0.3,
                 voice_collect_seconds: float = 2.0, max_collect_seconds: float = 60.0,
                 question_wait_seconds: float = 6.0,
                 what_goes_on: Optional[Callable[[], JarvisState]] = None):
        """
        Initialize state manager.

        Args:
            hot_window_seconds: Duration of hot window listening
            echo_tolerance: Delay before activating hot window (for echo suppression)
            voice_collect_seconds: Silence timeout for query collection
            max_collect_seconds: Maximum time to collect a single query
            question_wait_seconds: Silence timeout for a query with nothing in
                it yet; never shorter than ``voice_collect_seconds``
            what_goes_on: The state to publish as a hot window opens or
                ends, which may belong to something else (`state.spec.md`).
                Left out, the window's own: LISTENING, then IDLE
        """
        self.hot_window_seconds = hot_window_seconds
        self.echo_tolerance = echo_tolerance
        self.voice_collect_seconds = voice_collect_seconds
        self.max_collect_seconds = max_collect_seconds
        self.question_wait_seconds = question_wait_seconds
        self._what_goes_on = what_goes_on or self._what_it_shows

        # Current state
        self._state = ListeningState.WAKE_WORD
        self._state_lock = threading.Lock()

        # Collection state
        self._pending_query: str = ""
        self._last_voice_time: float = 0.0
        self._collect_start_time: float = 0.0
        # When his silence ran out while an utterance was open, until that
        # utterance joins the question or the collection ends; and whether
        # this question has been held already: it is held once.
        self._held_at: Optional[float] = None
        self._held_once = False

        # Hot window state
        self._hot_window_start_time: float = 0.0
        self._hot_window_span_start: float = 0.0  # When window span began (schedule time)
        self._hot_window_span_end: float = 0.0     # When window span ended (expiry time)

        # Timer-based hot window management
        self._hot_window_activation_timer: Optional[threading.Timer] = None
        self._hot_window_expiry_timer: Optional[threading.Timer] = None
        self._timer_lock = threading.Lock()
        self._voice_debug: bool = False  # Cache for use in timer callbacks

        # Stop flag for background threads
        self._should_stop = False

    def get_state(self) -> ListeningState:
        """Get current listening state."""
        with self._state_lock:
            return self._state

    def is_collecting(self) -> bool:
        """Check if currently in collection mode."""
        return self.get_state() == ListeningState.COLLECTING

    def is_hot_window_active(self) -> bool:
        """Check if hot window is currently active."""
        return self.get_state() == ListeningState.HOT_WINDOW

    def _what_it_shows(self) -> JarvisState:
        """The state to publish for this manager's own mode, all else apart."""
        if self.get_state() == ListeningState.WAKE_WORD:
            return JarvisState.IDLE
        return JarvisState.LISTENING

    def start_collection(self, initial_text: str = "", heard_at: Optional[float] = None) -> None:
        """
        Start query collection mode.

        Args:
            initial_text: Optional initial text to seed the collection
            heard_at: When his words ended, on the clock the audio was
                captured by; now if not given. The collection's silence is
                counted from there.
        """
        with self._state_lock:
            self._state = ListeningState.COLLECTING
            self._pending_query = initial_text.strip()
            self._last_voice_time = time.time() if heard_at is None else heard_at
            self._collect_start_time = self._last_voice_time
            self._held_at = None
            self._held_once = False

        start_time_str = datetime.fromtimestamp(self._collect_start_time).strftime('%H:%M:%S.%f')[:-3]
        debug_log(f"collection started at {start_time_str}: '{initial_text}'", "state")

        get_jarvis_state().set_state(JarvisState.LISTENING)
        debug_log("state set to LISTENING (collection started)", "state")

    def add_to_collection(self, text: str, heard_at: Optional[float] = None) -> None:
        """
        Add text to current collection.

        Args:
            text: Text to append to pending query
            heard_at: When his words ended, as for ``start_collection``.
        """
        if not self.is_collecting():
            return

        with self._state_lock:
            self._pending_query = (self._pending_query + " " + text).strip()
            self._last_voice_time = time.time() if heard_at is None else heard_at
            held_at, self._held_at = self._held_at, None

        if held_at is not None:
            debug_log(f"the utterance his silence was held for joins the question "
                      f"(held {self._last_voice_time - held_at:.2f}s)", "state")
        debug_log(f"added to collection: '{text}' -> '{self._pending_query}'", "state")

    def is_held(self) -> bool:
        """Whether the question is waiting for an utterance that was open
        when his silence ran out."""
        return self.is_collecting() and self._held_at is not None

    def get_pending_query(self) -> str:
        """Get the current pending query text."""
        with self._state_lock:
            return self._pending_query

    def clear_collection(self) -> str:
        """
        Clear and return the current pending query.

        Returns:
            The query that was being collected
        """
        with self._state_lock:
            query = self._pending_query
            collect_start_time = self._collect_start_time
            self._pending_query = ""
            self._held_at = None
            self._held_once = False
            if self._state == ListeningState.COLLECTING:
                self._state = ListeningState.WAKE_WORD

        if query and collect_start_time > 0:
            end_time = time.time()
            duration = end_time - collect_start_time
            start_time_str = datetime.fromtimestamp(collect_start_time).strftime('%H:%M:%S.%f')[:-3]
            end_time_str = datetime.fromtimestamp(end_time).strftime('%H:%M:%S.%f')[:-3]
            debug_log(f"collection cleared: '{query}' (started: {start_time_str}, ended: {end_time_str}, duration: {duration:.2f}s)", "state")
        else:
            debug_log(f"collection cleared: '{query}'", "state")

        # Note: Don't set the published state here - it will be set to THINKING or ASLEEP by caller

        return query

    def _silence_that_ends_it(self) -> float:
        """How long his silence lasts when the question being collected
        ends. With nothing in it yet he has still to begin, and is given
        longer; from his first words on, his usual silence ends it, so the
        longer wait delays no answer."""
        if holds_words(self._pending_query):
            return self.voice_collect_seconds
        return max(self.voice_collect_seconds, self.question_wait_seconds)

    def check_collection_timeout(self, now: Optional[float] = None,
                                 voice_going_on: bool = False) -> bool:
        """
        Check if collection should timeout due to silence or max duration.

        Args:
            now: When the audio being read was captured; the wall clock if
                not given. Audio read late is measured in its own time.
            voice_going_on: An utterance is still open that his silence
                may wait for: the first time it runs out in this question,
                it is not over until that utterance closes. The longest
                collection (``max_collect_seconds``) still ends it.

        Returns:
            True if collection should be finalized
        """
        if not self.is_collecting():
            return False

        current_time = time.time() if now is None else now
        silence_timeout = current_time - self._last_voice_time >= self._silence_that_ends_it()
        max_timeout = current_time - self._collect_start_time >= self.max_collect_seconds

        if silence_timeout and voice_going_on and not max_timeout:
            if self._held_at is not None:
                return False
            if not self._held_once:
                self._held_at = current_time
                self._held_once = True
                debug_log("collection held: his silence ran out while an utterance "
                          "is open", "state")
                return False
            debug_log("collection not held again: his silence was waited for once "
                      "in this question", "state")

        if silence_timeout or max_timeout:
            timeout_type = "silence" if silence_timeout else "max"
            held = ("" if self._held_at is None
                    else f", held {current_time - self._held_at:.2f}s for an open utterance")

            end_time = time.time()
            duration = end_time - self._collect_start_time
            start_time_str = datetime.fromtimestamp(self._collect_start_time).strftime('%H:%M:%S.%f')[:-3]
            end_time_str = datetime.fromtimestamp(end_time).strftime('%H:%M:%S.%f')[:-3]

            debug_log(f"collection timeout ({timeout_type}): '{self._pending_query}' (started: {start_time_str}, ended: {end_time_str}, duration: {duration:.2f}s{held})", "state")
            return True

        return False

    def was_speech_during_hot_window(self, utterance_start_time: float,
                                     utterance_end_time: float = 0.0) -> bool:
        """Check if speech overlapped with the hot window time span.

        Uses timestamps instead of a mutable boolean flag. This eliminates
        race conditions between the hot window expiry timer and slow Whisper
        transcription — the check works regardless of when the transcript arrives.

        Args:
            utterance_start_time: When VAD detected voice onset (time.time()).
                                  If 0, falls back to current state check.
            utterance_end_time: When the utterance ended (time.time()).
                                Used to detect overlap when the utterance started
                                before the span (e.g. mic picked up TTS echo)
                                but extended into the hot window period.

        Returns:
            True if:
            - Hot window is currently active, OR
            - Hot window activation is pending (echo_tolerance delay), OR
            - Speech started during the window span (even if window has since expired)
            - Speech started before the span but ended during it (overlap)
        """
        with self._state_lock:
            is_active = self._state == ListeningState.HOT_WINDOW
            span_start = self._hot_window_span_start
            span_end = self._hot_window_span_end

        with self._timer_lock:
            is_pending = self._hot_window_activation_timer is not None

        # Currently active — always accept regardless of timing
        if is_active:
            return True

        # No timestamp — fall back to current state
        if utterance_start_time <= 0:
            return is_pending

        # Pending activation — accept if speech started after scheduling
        if is_pending:
            return span_start <= 0 or utterance_start_time >= span_start

        # Window expired — accept if speech overlapped with the span
        # This handles two cases:
        # 1. Speech started within the span (normal hot window follow-up)
        # 2. Speech started before the span but ended during it (mic picked up
        #    TTS echo during playback, then user spoke during hot window —
        #    Whisper merges both into one chunk)
        if span_start > 0 and span_end > 0:
            if span_start <= utterance_start_time <= span_end:
                return True
            if (utterance_end_time > 0
                    and utterance_start_time < span_start
                    and utterance_end_time >= span_start):
                debug_log(
                    f"utterance overlaps hot window span "
                    f"(start={utterance_start_time:.2f} < span_start={span_start:.2f}, "
                    f"end={utterance_end_time:.2f} >= span_start)", "state"
                )
                return True

        return False

    def cancel_hot_window_activation(self) -> None:
        """Cancel any pending hot window activation timer.

        Call this when user starts a new query to prevent delayed activation
        from interfering with the current interaction.
        """
        with self._timer_lock:
            if self._hot_window_activation_timer is not None:
                self._hot_window_activation_timer.cancel()
                self._hot_window_activation_timer = None
                debug_log("cancelled pending hot window activation", "state")

    def _cancel_hot_window_expiry_timer(self) -> None:
        """Cancel the hot window expiry timer."""
        with self._timer_lock:
            if self._hot_window_expiry_timer is not None:
                self._hot_window_expiry_timer.cancel()
                self._hot_window_expiry_timer = None

    def _end_hot_window(self, how: str) -> bool:
        """End the hot window, if one is open: back to the wake word, and the
        LISTENING it showed goes with it. *how* it ended is for the log.
        Whether one was open."""
        with self._state_lock:
            if self._state != ListeningState.HOT_WINDOW:
                return False
            self._state = ListeningState.WAKE_WORD
            self._hot_window_span_end = time.time()

        expiry_time = self._hot_window_span_end
        duration = expiry_time - self._hot_window_start_time if self._hot_window_start_time > 0 else 0
        expiry_time_str = datetime.fromtimestamp(expiry_time).strftime('%H:%M:%S.%f')[:-3]
        debug_log(f"hot window {how} at {expiry_time_str} after {duration:.2f}s", "state")

        with get_jarvis_state().in_one_step() as shared:
            if shared.state == JarvisState.LISTENING:
                shared.set_state(self._what_goes_on())
            shown = shared.state
        debug_log(f"state is {shown.name} (hot window over)", "state")

        # Always show user-facing output
        try:
            print("💤 Returning to wake word mode\n", flush=True)
        except Exception:
            pass
        return True

    def close_hot_window(self) -> None:
        """No hot window from now on: an open one ends, and one about to open
        does not."""
        self.cancel_hot_window_activation()
        self._cancel_hot_window_expiry_timer()
        self._end_hot_window("closed")

    def _schedule_hot_window_expiry(self) -> None:
        """Schedule hot window expiry timer.

        This timer guarantees expiry will fire even if no audio is being processed.
        """
        self._cancel_hot_window_expiry_timer()

        def _expire():
            self._end_hot_window("expired (timer)")

        with self._timer_lock:
            self._hot_window_expiry_timer = threading.Timer(self.hot_window_seconds, _expire)
            self._hot_window_expiry_timer.daemon = True
            self._hot_window_expiry_timer.start()

        debug_log(f"scheduled hot window expiry in {self.hot_window_seconds}s", "state")

    def schedule_hot_window_activation(self, voice_debug: bool = False) -> None:
        """
        Schedule hot window activation after echo tolerance delay.

        Uses threading.Timer for reliable activation instead of daemon thread + sleep.

        Args:
            voice_debug: Whether to enable debug logging
        """
        schedule_time_str = datetime.fromtimestamp(time.time()).strftime('%H:%M:%S.%f')[:-3]
        debug_log(f"scheduling hot window activation at {schedule_time_str} (delay={self.echo_tolerance}s, should_stop={self._should_stop})", "state")

        # Cancel any pending activation first
        self.cancel_hot_window_activation()

        # Start a new window span — reset end so old expired spans don't interfere
        with self._state_lock:
            self._hot_window_span_start = time.time()
            self._hot_window_span_end = 0.0

        # Cache voice_debug for use in timer callbacks
        self._voice_debug = voice_debug

        def _activate():
            # One hold for both: a window closed as its time came
            # (`close_hot_window`) is cancelled here or found open.
            with self._timer_lock:
                if self._hot_window_activation_timer is not timer:
                    debug_log("hot window activation cancelled as it fired", "state")
                    return
                # Clear the timer reference now that it's fired
                self._hot_window_activation_timer = None

                # Check if we should still activate
                if self._should_stop:
                    debug_log("hot window activation cancelled (should_stop=True)", "state")
                    return

                with self._state_lock:
                    if self._state == ListeningState.COLLECTING:
                        # Don't overwrite a question the user has begun
                        if holds_words(self._pending_query):
                            debug_log("hot window activation cancelled (already collecting)", "state")
                            return
                        # The wait for one gives way to the window: he still
                        # needs no wake word, and has as long to begin
                        self.hot_window_seconds = max(self.hot_window_seconds,
                                                      self._silence_that_ends_it())
                        debug_log("the hot window takes the place of the wait for his question", "state")
                    self._state = ListeningState.HOT_WINDOW
                    self._hot_window_start_time = time.time()

            # The window is measured from this instant. Publishing the state
            # and telling the console come after: a clock started after that
            # work would make the window as long as the work is slow (a state
            # file on a slow disk, a console that blocks).
            self._schedule_hot_window_expiry()

            activation_time_str = datetime.fromtimestamp(self._hot_window_start_time).strftime('%H:%M:%S.%f')[:-3]
            debug_log(f"hot window activated at {activation_time_str} for {self.hot_window_seconds}s (after {self.echo_tolerance}s echo delay)", "state")

            # A window shorter than the announcement below can close before
            # the announcement is made; the published state and the console
            # then keep what the expiry told them.
            with get_jarvis_state().in_one_step() as shared:
                if self.get_state() != ListeningState.HOT_WINDOW:
                    return
                shown = self._what_goes_on()
                shared.set_state(shown)
            debug_log(f"state set to {shown.name} (hot window activated)", "state")

            # Always show user-facing output
            try:
                print(f"👂 Listening for follow-up ({int(self.hot_window_seconds)}s)...", flush=True)
            except Exception as e:
                debug_log(f"failed to print hot window message: {e}", "state")

        # Use Timer for more reliable activation
        timer = threading.Timer(self.echo_tolerance, _activate)
        timer.daemon = True
        with self._timer_lock:
            self._hot_window_activation_timer = timer
            timer.start()

        debug_log("hot window activation timer started", "state")

    def _should_expire_hot_window(self) -> bool:
        """Check if hot window should expire due to timeout.

        Note: With timer-based expiry, this is now mainly a fallback check.
        The timer should handle expiry automatically.
        """
        if not self.is_hot_window_active():
            return False
        current_time = time.time()
        return (current_time - self._hot_window_start_time) >= self.hot_window_seconds

    def check_hot_window_expiry(self, voice_debug: bool = False) -> bool:
        """
        Check and handle hot window expiry.

        Note: With timer-based expiry, this is now a fallback check.
        The timer should handle expiry automatically, but this method
        provides a synchronous check for the main audio processing loop.

        Args:
            voice_debug: Whether to enable debug logging

        Returns:
            True if hot window was expired
        """
        if self._should_expire_hot_window():
            # Cancel expiry timer since we're handling it here
            self._cancel_hot_window_expiry_timer()
            return self._end_hot_window("expired (poll)")
        return False

    def expire_hot_window(self, voice_debug: bool = False) -> None:
        """
        Manually expire the hot window.

        Args:
            voice_debug: Whether to enable debug logging
        """
        # Cancel expiry timer since we're manually expiring
        self._cancel_hot_window_expiry_timer()
        self._end_hot_window("manually expired")

    def stop(self) -> None:
        """Stop the state manager and cancel all timers."""
        self._should_stop = True

        # Cancel all timers
        self.cancel_hot_window_activation()
        self._cancel_hot_window_expiry_timer()

        with self._state_lock:
            self._state = ListeningState.WAKE_WORD
