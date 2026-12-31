"""The published state when one thing ends while another goes on.

What she does overlaps. He asks his next question while she answers the last
one, so the hot window of that answer opens while she thinks of the next. He
holds the dictation key while she speaks, or while she waits for a follow-up.
What begins publishes its state. What ends takes down the state it left, and
no other: whatever has begun since keeps its own (`jarvis/state.spec.md`,
"What ends takes down its own state").

More than the display hangs on it. A restart for new code waits for idle: an
idle shown during a dictation would let it cut him off, and a state nobody
takes down would put it off until his next question.

Her voice here is a real speech engine over a stand-in for its model and its
speakers: its queue, its callbacks and the state it publishes are its own.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from itertools import count
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from jarvis import daemon
from jarvis.latency import get_latency_journal
from jarvis.state import JarvisState, get_jarvis_state
from jarvis.utils.echo_cancellation import ECHO_CANCELLER

from test_a_stop_word_stops_the_whole_reply import ENGINES, _rig_of
from test_a_turn_without_a_reply import (  # noqa: F401  (fixtures)
    _ANNOUNCED,
    _engine,
    _he_asks,
    _he_calls_her,
    _he_dictates,
    _in_turn,
    _she_has_said_all_she_had_to,
    console,
    listener,
    published,
    tune,
)
from test_elle_entend_pendant_qu_elle_reflechit import (
    WAIT,
    _asks,
    _HeldTurns,
    _settled,
    _wait_for,
)
from test_his_silence_waits_for_an_open_utterance import _listener as _hearing_every_frame
from test_his_silence_waits_for_an_open_utterance import _Mouth
from test_hot_window_input import (
    _console_lines,
    _install_intent_judge,
    _make_judgment,
    _SilentTune,
    _wait_for_hot_window_active,
)

pytestmark = pytest.mark.unit

IDLE, LISTENING, THINKING, SPEAKING, DICTATING = (
    JarvisState.IDLE, JarvisState.LISTENING, JarvisState.THINKING,
    JarvisState.SPEAKING, JarvisState.DICTATING)
PASTING = JarvisState.DICTATION_PROCESSING

_REPLY = "Il fera douze degrés."
_REMINDER = "Pense à appeler le dentiste."


@pytest.fixture
def voice(request, monkeypatch, tmp_path):
    """Her voice, over Piper unless the test names another engine."""
    rig = _rig_of(getattr(request, "param", "piper"), monkeypatch, tmp_path, publishes=True)
    rig.start_worker()
    yield rig
    rig.close()


@pytest.fixture
def her_voice_waits(voice):
    """Her voice stays on the first thing she says until the gate opens."""
    voice.gate = threading.Event()
    yield voice.gate
    voice.gate.set()


def _shown():
    return get_jarvis_state().state


def _printed(console, emoji):  # noqa: F811
    """Whether the console has had its line for a hot window: it opens on 👂
    and closes on 💤, each printed once the state is out."""
    return _wait_for(lambda: any(emoji in line for line in _console_lines(console)))


def _nothing(_listener):
    pass


_HE_STARTS = pytest.mark.parametrize("he_starts", [
    pytest.param(_he_calls_her, id="a-question"),
    pytest.param(_he_dictates, id="a-dictation"),
])


# ── A reply begins ─────────────────────────────────────────────────────


@pytest.mark.parametrize("sentences", [
    pytest.param((), id="said-whole"),
    pytest.param((_ANNOUNCED,), id="said-as-it-comes"),
])
def test_she_goes_from_thinking_to_speaking(listener, tune, published, sentences):  # noqa: F811
    """The tune stops as she begins to speak, and shows nothing of it."""
    _he_asks(listener, _engine(*sentences, reply=" ".join((*sentences, _REPLY))))
    assert _wait_for(lambda: published[-1] == LISTENING), f"she is shown {published[-1].value}"
    assert not tune.playing

    listener.state_manager.expire_hot_window()

    assert _in_turn(published) == [THINKING, SPEAKING, LISTENING, IDLE]


def test_she_is_shown_thinking_until_her_voice_takes_her_answer_up(
        listener, voice):  # noqa: F811
    """The turn is over a moment before: her engine is still telling of what
    it said last."""
    told = threading.Event()
    voice.engine.speak("", completion_callback=lambda: told.wait(WAIT))

    _he_asks(listener, _engine(reply=_REPLY))
    shown = _shown()
    told.set()

    assert shown == THINKING


@_HE_STARTS
def test_a_reply_that_begins_leaves_alone_what_he_has_started(
        listener, voice, tune, published, he_starts):  # noqa: F811
    """While the engine worked on it, the tune still playing."""
    def engine(*_args, **_kwargs):
        he_starts(listener)
        return _REPLY

    _he_asks(listener, engine)
    _she_has_said_all_she_had_to(voice)

    assert voice.heard == [_REPLY]
    assert IDLE not in published


@pytest.mark.parametrize("he_starts, shown", [
    pytest.param(_nothing, IDLE, id="nothing"),
    pytest.param(_he_calls_her, LISTENING, id="a-question"),
    pytest.param(_he_dictates, DICTATING, id="a-dictation"),
])
def test_a_reply_her_voice_does_not_take_leaves_alone_what_he_has_started(
        listener, voice, tune, monkeypatch, he_starts, shown):  # noqa: F811
    def refuses(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")

    def engine(*_args, **_kwargs):
        he_starts(listener)
        return _REPLY

    monkeypatch.setattr(voice.engine, "speak", refuses)

    _he_asks(listener, engine)

    assert _shown() == shown


def test_an_answer_her_voice_takes_no_more_of_ends_idle(
        listener, voice, her_voice_waits, monkeypatch):  # noqa: F811
    """She is on its first sentence, and nothing will tell when she is done."""
    says = voice.engine.speak

    def refuses_the_rest(text, **kwargs):
        if text != _ANNOUNCED:
            raise RuntimeError("can't start new thread")
        says(text, **kwargs)

    def engine(*_args, on_token=None, **_kwargs):
        on_token(f"{_ANNOUNCED} ")
        assert voice.entered.wait(WAIT)
        return f"{_ANNOUNCED} {_REPLY}"

    monkeypatch.setattr(voice.engine, "speak", refuses_the_rest)

    _he_asks(listener, engine)
    her_voice_waits.set()

    assert _wait_for(lambda: not voice.engine.is_speaking())
    assert voice.heard == [_ANNOUNCED]
    assert _shown() == IDLE


def test_last_words_her_voice_does_not_take_end_idle(listener, voice, monkeypatch):  # noqa: F811
    """She says goodbye, then has no reply: her voice was given nothing, so
    nothing tells when it is over."""
    def refuses(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")

    def engine(*_args, on_token=None, **_kwargs):
        on_token(f"{_ANNOUNCED} ")
        return None

    monkeypatch.setattr(voice.engine, "speak", refuses)

    _he_asks(listener, engine)

    assert _shown() == IDLE


def test_a_turn_that_fails_before_it_reaches_the_engine_ends_idle(
        listener, tune, published, monkeypatch):  # noqa: F811
    def fails(*_args):
        raise OSError("the journal is out of reach")

    monkeypatch.setattr(get_latency_journal(), "begin_turn", fails)

    _he_asks(listener, _engine(reply=_REPLY))

    assert not tune.playing
    assert _in_turn(published) == [THINKING, IDLE]


def test_a_question_set_aside_takes_down_what_showed_it_coming(
        listener, voice, monkeypatch):  # noqa: F811
    """He asks it before she asks hers, so it does not answer hers. It waits
    for her to be silent, and she is shown thinking of it by then."""
    from jarvis.memory.conversation import DialogueMemory

    listener.cfg.hot_window_enabled = False
    listener.dialogue_memory = DialogueMemory()
    asks, may_answer = _asks(listener.dialogue_memory), listener._may_answer_now

    def engine(*args, **kwargs):
        listener._last_heard_at = time.time()
        listener._hand_over("quelle heure est-il")
        return asks(*args, **kwargs)

    def once_she_is_shown_thinking_of_it(turn):
        if voice.heard:
            assert _wait_for(lambda: _shown() == THINKING)
        return may_answer(turn)

    monkeypatch.setattr(listener, "_may_answer_now", once_she_is_shown_thinking_of_it)

    _he_asks(listener, engine)

    assert len(voice.heard) == 1, "it was answered"
    assert _shown() == IDLE


def test_a_turn_is_over_once_what_it_ends_on_is_shown(listener, monkeypatch):  # noqa: F811
    """Whoever waits for her to be done with it reads the state it ends on."""
    manager, owed = get_jarvis_state(), []
    publish = manager.set_state

    def set_state(state):
        if state == IDLE:
            owed.append(listener._replies_owed)
        publish(state)

    monkeypatch.setattr(manager, "set_state", set_state)

    _he_asks(listener, _engine(reply=None))

    assert owed == [1]


def test_a_turn_that_is_over_never_counts_as_one_she_prepares(listener):  # noqa: F811
    """Looked at from another thread at any point of its end."""
    prepared = []

    class Watched(type(listener)):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name in ("_replies_owed", "_turn_in_hand") and ended:
                prepared.append(self._an_answer_is_prepared())

    ended = []
    listener.__class__ = Watched

    _he_asks(listener, lambda *_args, **_kwargs: ended.append(True))

    assert prepared == [False, False]


def test_a_stop_as_she_begins_to_speak_ends_idle_once_the_turn_is_over(
        listener, voice, published, monkeypatch):  # noqa: F811
    """The stop shows idle first, and SPEAKING lands behind it. The model is
    still writing."""
    manager, stops = get_jarvis_state(), []
    publish = manager.set_state

    def set_state(state):
        if state == SPEAKING and not stops:
            stops.append(threading.Thread(target=listener._process_transcript, args=("stop",),
                                          kwargs={"utterance_energy": 0.02}))
            stops[0].start()
            stops[0].join(WAIT)
        publish(state)

    def engine(*_args, on_token=None, **_kwargs):
        on_token(f"{_ANNOUNCED} ")
        assert _wait_for(lambda: published[-1] == SPEAKING)
        return f"{_ANNOUNCED} {_REPLY}"

    monkeypatch.setattr(manager, "set_state", set_state)

    _he_asks(listener, engine)

    assert _in_turn(published) == [THINKING, IDLE, SPEAKING, IDLE]


def test_a_stop_silences_the_tune_at_once(listener, tune):  # noqa: F811
    """The engine can be a while finishing the turn, unheard."""
    playing = []

    def engine(*_args, **_kwargs):
        listener._process_transcript("stop", utterance_energy=0.02)
        playing.append(tune.playing)
        return _REPLY

    _he_asks(listener, engine)

    assert playing == [False]


def test_a_stop_said_with_her_name_leaves_her_idle(listener):  # noqa: F811
    """With no tune playing, her name shows LISTENING before it is known for
    a stop."""
    shown = []

    def engine(*_args, **_kwargs):
        listener._process_transcript("jarvis stop", utterance_energy=0.02)
        shown.append(_shown())

    _he_asks(listener, engine)

    assert shown == [IDLE]


# ── She wakes up, and is put to sleep ──────────────────────────────────
#
# She is shown asleep until her microphone hears, and the desktop app shows
# her so again once she is stopped. What she was at can end after that.


def test_a_microphone_that_comes_late_leaves_her_speaking(
        listener, voice, her_voice_waits):  # noqa: F811
    """She says a reminder while she waits for one."""
    listener.enqueue_reply(_REMINDER)
    assert voice.entered.wait(WAIT)

    listener._announce_listening()

    assert _shown() == SPEAKING


def test_she_is_idle_once_her_microphone_hears(listener):  # noqa: F811
    listener._announce_listening()

    assert _shown() == IDLE


def test_a_window_that_closes_once_she_is_put_to_sleep_leaves_her_asleep(listener):  # noqa: F811
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)
    get_jarvis_state().set_state(JarvisState.ASLEEP)

    listener.state_manager.expire_hot_window()

    assert _shown() == JarvisState.ASLEEP


def test_no_window_opens_once_she_is_put_to_sleep(listener):  # noqa: F811
    """Her engine can report her last word after she is stopped."""
    windows = listener.state_manager
    windows.stop()
    get_jarvis_state().set_state(JarvisState.ASLEEP)

    listener.activate_hot_window(quiet_tail=0.0)
    time.sleep(windows.echo_tolerance + 0.1)

    assert not windows.is_hot_window_active()
    assert _shown() == JarvisState.ASLEEP


def test_an_answer_that_ends_once_she_is_put_to_sleep_leaves_her_asleep(
        listener, voice, her_voice_waits):  # noqa: F811
    listener.cfg.hot_window_enabled = False
    _he_asks(listener, _engine(reply=_REPLY))
    assert voice.entered.wait(WAIT)
    get_jarvis_state().set_state(JarvisState.ASLEEP)

    her_voice_waits.set()
    _she_has_said_all_she_had_to(voice)

    assert _shown() == JarvisState.ASLEEP


# ── What she says next ─────────────────────────────────────────────────


@pytest.mark.parametrize("voice", ["kyutai"], indirect=True)
def test_the_end_of_an_answer_leaves_alone_what_she_says_next(
        listener, voice, monkeypatch):  # noqa: F811
    """This engine is at the next thing to say while it reports the end of
    the last one."""
    listener.cfg.hot_window_enabled = False
    quiet_tail = voice.engine.quiet_tail

    def reports_late():
        if voice.gate is None:
            voice.gate = threading.Event()
            listener.enqueue_reply(_REMINDER)
            assert voice.entered.wait(WAIT)
        return quiet_tail()

    monkeypatch.setattr(voice.engine, "quiet_tail", reports_late)

    _he_asks(listener, _engine(reply=_REPLY))
    assert _wait_for(lambda: voice.synthesised == [_REPLY, _REMINDER]), voice.synthesised
    assert _wait_for(lambda: listener.echo_detector.last_sound_time)
    time.sleep(0.1)  # the time for the end of the answer to be shown
    assert _shown() == SPEAKING

    voice.gate.set()
    assert _wait_for(lambda: _shown() == IDLE), "she is still shown speaking"


@pytest.mark.parametrize("window", [
    pytest.param(True, id="a-window"), pytest.param(False, id="no-window")])
def test_what_she_says_gives_way_to_the_next_answer_she_prepares(
        listener, voice, published, window):  # noqa: F811
    """His next question can be with the engine before her voice has taken the
    answer to the first up: she is then shown speaking over it."""
    listener.cfg.hot_window_enabled = window
    engine, told = _HeldTurns(reply=_REPLY), threading.Event()
    voice.engine.speak("", completion_callback=lambda: told.wait(WAIT))
    engine.releases[0].set()
    with patch("jarvis.reply.engine.run_reply_engine", side_effect=engine):
        listener._hand_over("quel temps fera-t-il demain")
        listener._hand_over("quelle heure est-il")
        assert engine.started[1].wait(WAIT)
        told.set()
        try:
            assert _wait_for(lambda: _in_turn(published) == [THINKING, SPEAKING, THINKING]), \
                f"she is shown {published[-1].value}"
        finally:
            engine.release_all()
            assert _settled(listener)


# ── His question ends ──────────────────────────────────────────────────


def _he_has_asked(listener, words):  # noqa: F811
    """A question he asked a while ago: his silence has run out on it."""
    listener.state_manager.start_collection(words, heard_at=time.time() - WAIT)
    listener._check_query_timeout()
    assert not listener.state_manager.is_collecting(), "he is asking it still"


def test_a_question_asked_again_leaves_her_thinking_of_the_first(listener):  # noqa: F811
    """It is answered once: nothing of it is handed over."""
    query, shown = "quel temps fera-t-il demain", []

    def engine(*_args, **_kwargs):
        _he_has_asked(listener, query)
        shown.append(_shown())

    _he_asks(listener, engine, query)

    assert shown == [THINKING]


def test_a_question_she_has_just_taken_up_shows_her_thinking(listener, monkeypatch):  # noqa: F811
    """The thread that answers him has it, and has not begun."""
    hand_over, take_turn, begins = listener._hand_over, listener._take_turn, threading.Event()

    def taken_up(query):
        hand_over(query)
        assert _wait_for(listener._turns.empty)

    monkeypatch.setattr(listener, "_hand_over", taken_up)
    monkeypatch.setattr(listener, "_take_turn",
                        lambda turn: begins.wait(WAIT) and take_turn(turn))
    with patch("jarvis.reply.engine.run_reply_engine", side_effect=_engine(reply=None)):
        _he_has_asked(listener, "quelle heure est-il")
        shown = _shown()
        begins.set()
        assert _settled(listener)

    assert shown == THINKING


def test_a_question_she_sets_aside_leaves_her_idle(listener, monkeypatch):  # noqa: F811
    """He said it before hers, so she does not answer it."""
    monkeypatch.setattr(listener, "_may_answer_now", lambda turn: False)

    _he_has_asked(listener, "quelle heure est-il")

    assert _settled(listener)
    assert _shown() == IDLE


def test_a_question_that_waits_for_her_to_be_silent_leaves_her_speaking(
        listener, voice, her_voice_waits):  # noqa: F811
    listener.enqueue_reply(_REMINDER)
    assert voice.entered.wait(WAIT)

    with patch("jarvis.reply.engine.run_reply_engine", side_effect=_engine(reply=None)):
        _he_has_asked(listener, "quelle heure est-il")
        assert _shown() == SPEAKING
        her_voice_waits.set()
        assert _settled(listener)


def _he_waits_for_his_words(listener):  # noqa: F811
    listener.dictation_started()
    listener.dictation_processing()


def _he_dictates_again(listener):  # noqa: F811
    _he_waits_for_his_words(listener)
    listener.dictation_ended()
    listener.dictation_started()


@pytest.mark.parametrize("he_starts, shown", [
    pytest.param(_he_calls_her, LISTENING, id="a-question"),
    pytest.param(_he_dictates, DICTATING, id="a-dictation"),
    pytest.param(_he_waits_for_his_words, PASTING, id="his-words-being-pasted"),
    pytest.param(_he_dictates_again, DICTATING, id="a-second-dictation"),
])
def test_what_she_says_over_what_he_does_gives_way_to_it(
        listener, voice, published, he_starts, shown):  # noqa: F811
    """She is shown speaking for as long as she speaks."""
    listener.cfg.hot_window_enabled = False
    he_starts(listener)
    get_jarvis_state().set_state(shown)

    listener.enqueue_reply(_REMINDER)

    assert _wait_for(lambda: SPEAKING in published), "she did not speak"
    _she_has_said_all_she_had_to(voice)
    assert _in_turn(published)[-2:] == [SPEAKING, shown]


# ── A hot window opens, and closes ─────────────────────────────────────


@contextmanager
def _she_thinks_of_the_next(listener, voice, monkeypatch, *, saying=None):  # noqa: F811
    """He has asked a second question over her answer to the first. Her voice
    reports the end of that answer a moment late: its window opens once the
    second question is with the engine, which holds it. She has said
    *saying* of the second answer by then."""
    engine = _HeldTurns(reply=_REPLY)
    voice.gate = threading.Event()
    quiet_tail = voice.engine.quiet_tail

    def reports_late():
        engine.started[1].wait(WAIT)
        return quiet_tail()

    def answers(*args, on_token=None, **kwargs):
        if saying and engine.started[0].is_set():
            on_token(f"{saying} ")
        return engine(*args, **kwargs)

    monkeypatch.setattr(voice.engine, "quiet_tail", reports_late)
    engine.releases[0].set()
    with patch("jarvis.reply.engine.run_reply_engine", side_effect=answers):
        listener._hand_over("quel temps fera-t-il demain")
        assert voice.entered.wait(WAIT)
        listener._hand_over("quelle heure est-il")
        voice.gate.set()
        assert engine.started[1].wait(WAIT)
        try:
            yield
        finally:
            engine.release_all()
            assert _settled(listener)


def _its_time_runs_out(_windows):
    """Its own timer closes it."""


def _the_audio_loop_finds_it_over(windows):
    windows.hot_window_seconds = 0.0
    assert windows.check_hot_window_expiry()


_HOWEVER_IT_CLOSES = pytest.mark.parametrize("lasts, it_closes", [
    pytest.param(0.4, _its_time_runs_out, id="on-its-timer"),
    pytest.param(WAIT, _the_audio_loop_finds_it_over, id="in-the-audio-loop"),
    pytest.param(WAIT, lambda windows: windows.expire_hot_window(), id="by-hand"),
])


@_HOWEVER_IT_CLOSES
@pytest.mark.parametrize("saying, shown", [
    pytest.param(None, [THINKING], id="she-thinks"),
    # … and is silent again while the model writes the rest.
    pytest.param("Voyons cela.", [THINKING, SPEAKING, THINKING], id="she-has-said-some"),
])
def test_a_window_leaves_her_next_answer_alone(
        listener, voice, console, published, monkeypatch,  # noqa: F811
        saying, shown, lasts, it_closes):
    """The window of the answer before it opens and closes while she is at it:
    neither shows her listening, or idle."""
    listener.cfg.hot_window_seconds = lasts

    with _she_thinks_of_the_next(listener, voice, monkeypatch, saying=saying):
        assert _printed(console, "👂"), "the window did not open"
        it_closes(listener.state_manager)
        assert _printed(console, "💤"), "the window did not close"

        assert _wait_for(lambda: _in_turn(published) == [THINKING, SPEAKING, *shown]), published


def test_a_window_leaves_what_she_says_alone(
        listener, voice, her_voice_waits, console, published):  # noqa: F811
    """A reminder waits for her to be silent, and not for the window of what
    she said before it. The reminder's own window shows."""
    listener.enqueue_reply(_REMINDER)
    assert voice.entered.wait(WAIT)

    listener.state_manager.schedule_hot_window_activation()
    assert _printed(console, "👂"), "the window did not open"
    listener.state_manager.expire_hot_window()
    assert _in_turn(published) == [SPEAKING]

    her_voice_waits.set()
    assert _wait_for(lambda: published[-1] == LISTENING), f"she is shown {published[-1].value}"


def test_a_window_over_before_it_is_shown_ends_idle(
        listener, voice, console, published, monkeypatch):  # noqa: F811
    """Its time can run out first, on a machine that is held up."""
    windows = listener.state_manager
    monkeypatch.setattr(windows, "_schedule_hot_window_expiry", windows.expire_hot_window)

    _he_asks(listener, _engine(reply=_REPLY))
    _she_has_said_all_she_had_to(voice)
    assert _printed(console, "💤"), "the window did not open"

    assert _wait_for(lambda: published[-1] == IDLE), f"she is shown {published[-1].value}"
    assert _in_turn(published) == [THINKING, SPEAKING, IDLE]
    assert not any("👂" in line for line in _console_lines(console)), "it was announced"


def test_a_window_that_gives_way_to_his_question_shows_it(
        listener, voice, published):  # noqa: F811
    """He is asking his next one when she ends."""
    listener.state_manager.start_collection("quelle heure est-il")

    listener.enqueue_reply(_REMINDER)
    assert _wait_for(lambda: voice.heard == [_REMINDER])

    assert _wait_for(lambda: published[-1] == LISTENING), f"she is shown {published[-1].value}"
    assert _in_turn(published) == [LISTENING, SPEAKING, LISTENING]
    assert listener.state_manager.is_collecting()


def test_a_window_he_does_not_wait_for_gives_way_to_his_question(
        listener, voice, published):  # noqa: F811
    """She ends as he asks, and what he was saying meanwhile completes the
    question before her window opens: it does not."""
    _install_intent_judge(listener, _make_judgment(query="et à paris"))
    listener.state_manager.echo_tolerance = WAIT
    listener.state_manager.start_collection("quelle heure est-il")
    began_at = time.time()
    listener.enqueue_reply(_REMINDER)
    assert _wait_for(lambda: voice.heard == [_REMINDER])
    _she_has_said_all_she_had_to(voice)
    assert _shown() == SPEAKING

    listener._process_transcript("et à paris", utterance_energy=0.02,
                                 utterance_start_time=began_at, utterance_end_time=time.time())

    assert listener.state_manager.get_pending_query() == "quelle heure est-il et à paris"
    assert _in_turn(published) == [LISTENING, SPEAKING, LISTENING]


@_HE_STARTS
@_HOWEVER_IT_CLOSES
def test_a_window_that_closes_leaves_alone_what_he_has_just_started(
        listener, console, published, monkeypatch, he_starts, lasts, it_closes):  # noqa: F811
    """It is over, and idle is not out yet."""
    windows, started = listener.state_manager, []
    in_one_step = get_jarvis_state().in_one_step
    windows.hot_window_seconds = lasts
    windows.schedule_hot_window_activation()
    assert _printed(console, "👂"), "the window did not open"

    def as_it_publishes():
        if not started:
            started.append(True)
            he_starts(listener)
            started.append(_shown())
        return in_one_step()

    monkeypatch.setattr(get_jarvis_state(), "in_one_step", as_it_publishes)
    it_closes(windows)
    assert _printed(console, "💤"), "the window did not close"

    assert [True, _shown()] == started


def test_a_window_that_closes_leaves_alone_the_next_one(
        listener, console, monkeypatch):  # noqa: F811
    """It is over, and idle is not out yet."""
    windows, opened = listener.state_manager, []
    in_one_step = get_jarvis_state().in_one_step
    windows.hot_window_seconds = WAIT
    windows.schedule_hot_window_activation()
    assert _printed(console, "👂"), "the window did not open"

    def as_it_publishes():
        if not opened:
            opened.append(True)
            windows.schedule_hot_window_activation()
            assert _wait_for_hot_window_active(listener, timeout=WAIT)
        return in_one_step()

    monkeypatch.setattr(get_jarvis_state(), "in_one_step", as_it_publishes)
    windows.expire_hot_window()

    assert windows.is_hot_window_active()
    assert _shown() == LISTENING


@pytest.fixture
def she_is_quicker(published, monkeypatch):  # noqa: F811
    """She is done saying an answer before the thread that ran the turn is
    done with the turn."""
    monkeypatch.setattr(get_latency_journal(), "flush", lambda: _wait_for(
        lambda: SPEAKING in published and published[-1] != SPEAKING))


@pytest.mark.parametrize("window, ends_on", [
    pytest.param(True, LISTENING, id="a-window"), pytest.param(False, IDLE, id="no-window")])
def test_an_answer_he_has_heard_is_prepared_no_more(
        listener, voice, published, she_is_quicker, window, ends_on):  # noqa: F811
    listener.cfg.hot_window_enabled = window

    _he_asks(listener, _engine(reply=_REPLY))

    assert _in_turn(published) == [THINKING, SPEAKING, ends_on]


def test_an_answer_he_has_heard_gives_way_to_the_question_that_waits(
        listener, voice, published, she_is_quicker):  # noqa: F811
    listener.cfg.hot_window_enabled = False
    replies = iter([_REPLY, None])

    def engine(*_args, **_kwargs):
        reply = next(replies)
        if reply:
            listener._hand_over("quelle heure est-il")
        return reply

    _he_asks(listener, engine)

    assert _in_turn(published) == [THINKING, SPEAKING, THINKING, IDLE]


# ── He starts something at the very moment a state goes out ────────────


def _her_window_closes(listener, _voice):  # noqa: F811
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)
    listener.state_manager.expire_hot_window()


def _her_answer_ends(listener, voice):  # noqa: F811
    listener.cfg.hot_window_enabled = False
    _he_asks(listener, _engine(reply=_REPLY))
    _she_has_said_all_she_had_to(voice)


def _her_window_opens(listener, _voice):  # noqa: F811
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() != JarvisState.ASLEEP)


@pytest.mark.parametrize("happens, goes_out, he_starts, shown", [
    pytest.param(_her_window_closes, IDLE, _he_calls_her, LISTENING, id="her-window-closes"),
    pytest.param(_her_answer_ends, IDLE, _he_calls_her, LISTENING, id="her-answer-ends"),
    pytest.param(_her_window_opens, LISTENING, _he_dictates, DICTATING, id="her-window-opens"),
])
def test_what_he_starts_as_a_state_goes_out_is_shown_after_it(
        listener, voice, monkeypatch, happens, goes_out, he_starts, shown):  # noqa: F811
    """She has made sure that nothing else goes on, and he starts something
    before the state she decided on is out: hers lands first, then his."""
    manager, his = get_jarvis_state(), []
    publish = manager.set_state

    def set_state(state):
        if state == goes_out and not his:
            his.append(threading.Thread(target=he_starts, args=(listener,)))
            his[0].start()
            his[0].join(0.3)  # as far as it gets before hers is out
        publish(state)

    monkeypatch.setattr(manager, "set_state", set_state)

    happens(listener, voice)

    his[0].join(WAIT)
    assert _shown() == shown


# ── He dictates ────────────────────────────────────────────────────────


@pytest.mark.parametrize("opened", [
    pytest.param(True, id="open"), pytest.param(False, id="about-to-open")])
def test_a_dictation_closes_the_hot_window(listener, published, opened):  # noqa: F811
    windows = listener.state_manager
    windows.hot_window_seconds = 0.2
    windows.schedule_hot_window_activation()
    if opened:
        assert _wait_for(lambda: _shown() == LISTENING)

    listener.dictation_started()
    time.sleep(0.5)  # the time for it to open and to close

    assert not windows.is_hot_window_active()
    assert _shown() == published[-1] == DICTATING


def test_a_window_whose_time_has_just_come_does_not_open_over_a_dictation(listener):  # noqa: F811
    windows = listener.state_manager
    windows.schedule_hot_window_activation()
    timer = windows._hot_window_activation_timer
    timer.cancel()

    listener.dictation_started()
    timer.function()  # it had gone off as he held the key

    assert not windows.is_hot_window_active()
    assert _shown() == DICTATING


def test_a_window_closed_as_it_opens_is_closed(listener, monkeypatch):  # noqa: F811
    """He holds the key between the moment its time comes and its opening."""
    windows = listener.state_manager
    windows.schedule_hot_window_activation()
    timer = windows._hot_window_activation_timer
    timer.cancel()
    lock, closes = windows._state_lock, [threading.Thread(target=windows.close_hot_window)]

    class HeldUp:
        def __enter__(self):
            if threading.current_thread() is opens and not closes[0].ident:
                closes[0].start()
                closes[0].join(0.3)  # as far as it gets before it opens
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    opens = threading.Thread(target=timer.function)
    monkeypatch.setattr(windows, "_state_lock", HeldUp())

    opens.start()
    opens.join(WAIT)
    closes[0].join(WAIT)

    assert not windows.is_hot_window_active()


@pytest.mark.parametrize("he, shown", [
    pytest.param(lambda her: her.dictation_started(), DICTATING, id="holds-the-key"),
    pytest.param(lambda her: her.dictation_processing(), PASTING, id="lets-go-of-it"),
])
def test_a_step_of_his_dictation_is_known_before_it_is_shown(
        listener, monkeypatch, he, shown):  # noqa: F811
    """Her microphone is first heard right after it."""
    listener._dictation_active = shown == PASTING
    manager = get_jarvis_state()
    publish, hears = manager.set_state, iter([listener._announce_listening])

    def set_state(state):
        publish(state)
        next(hears, lambda: None)()

    monkeypatch.setattr(manager, "set_state", set_state)

    he(listener)

    assert _shown() == shown


def test_a_window_that_opens_as_he_presses_the_key_leaves_his_dictation_shown(
        listener, monkeypatch):  # noqa: F811
    """She shows that he dictates, its time comes, and she closes it."""
    windows, manager = listener.state_manager, get_jarvis_state()
    windows.schedule_hot_window_activation()
    timer = windows._hot_window_activation_timer
    timer.cancel()
    publish, goes_off = manager.set_state, iter([timer.function])

    def set_state(state):
        publish(state)
        next(goes_off, lambda: None)()

    monkeypatch.setattr(manager, "set_state", set_state)

    listener.dictation_started()

    assert not windows.is_hot_window_active()
    assert _shown() == DICTATING


def test_a_dictation_that_begins_as_a_window_is_scheduled_closes_it(
        listener, voice, monkeypatch):  # noqa: F811
    seconds = listener.hot_window_duration

    def he_presses_the_key():
        listener.dictation_started()
        return seconds()

    monkeypatch.setattr(listener, "hot_window_duration", he_presses_the_key)

    listener.activate_hot_window(quiet_tail=0.0)

    assert not _wait_for(listener.state_manager.is_hot_window_active, 1.5)


def test_what_he_says_once_he_has_dictated_is_no_follow_up(listener):  # noqa: F811
    """Without her name it is not for her: her window went with his dictation."""
    _install_intent_judge(listener, None)
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for_hot_window_active(listener)

    listener.dictation_started()
    listener.dictation_ended()
    said_at = time.time() + 0.05
    listener._process_transcript("et après-demain", utterance_energy=0.02,
                                 utterance_start_time=said_at, utterance_end_time=said_at + 1)

    assert not listener.state_manager.is_collecting()


@pytest.mark.parametrize("heard_late", [
    pytest.param(True, id="its-end-heard-late"),
    # The clock both are read from moves by steps of several milliseconds.
    pytest.param(False, id="its-end-and-the-key-at-one-time")])
def test_what_he_was_saying_as_he_held_the_key_ends_there(
        console, monkeypatch, heard_late):  # noqa: F811
    """He began it in her window, so it follows up on what she said. What he
    says once he has dictated is not the rest of it."""
    listener, clock, read = _hearing_every_frame(), [time.time()], []
    windows, mouth = listener.state_manager, _Mouth(listener)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(listener, "_process_transcript",
                        lambda _text, _energy, began, ended, **_: read.append((began, ended)))
    windows.schedule_hot_window_activation()
    assert _wait_for(windows.is_hot_window_active)

    mouth.now = clock[0] + 1
    mouth.keeps_quiet(0.5)
    mouth.starts_saying("et après-demain", 0.5)
    if heard_late:
        clock[0] = held_at = mouth.now + 0.5
        listener.dictation_started()
        mouth.goes_on(0.5 - mouth.step)
    else:
        clock[0] = held_at = mouth.now
        mouth.goes_on(mouth.step)
        listener.dictation_started()
    clock[0] = mouth.now = back_at = held_at + 5
    listener.dictation_ended()
    mouth.says("on se voit à midi")

    assert [windows.was_speech_during_hot_window(began) for began, _ in read] == [True, False]
    assert held_at - 0.1 < read[0][1] <= held_at, "she lost the last of it"
    assert read[1][0] >= back_at, "it begins with a sound from before he dictated"
    windows.stop()


@pytest.mark.parametrize("readings_before", [0, 1])
def test_nothing_she_hears_is_dated_after_the_key_he_holds(
        listener, monkeypatch, readings_before):  # noqa: F811
    """He presses it as the microphone delivers a sound, at one reading of
    the clock or the next. Dated after it, that sound would pass for the
    beginning of what he says next."""
    heard, seconds = [], count()
    presses = iter([lambda: None] * readings_before + [listener.dictation_started])

    def clock():
        next(presses, lambda: None)()
        return float(next(seconds))

    monkeypatch.setattr(ECHO_CANCELLER, "hear", lambda at, *_: heard.append(at))
    monkeypatch.setattr(time, "time", clock)

    listener._on_audio(np.zeros((320, 1), dtype=np.float32), 320, None, None)
    for press in presses:  # it was over before he did
        press()

    assert [at for at in heard if at > listener._dictated_at] == []


def test_no_window_opens_on_a_reply_that_ends_while_he_dictates(
        listener, voice, published):  # noqa: F811
    """What he says is for another application, and when she stopped is known
    all the same."""
    def engine(*_args, **_kwargs):
        listener.dictation_started()
        return _REPLY

    _he_asks(listener, engine)
    _she_has_said_all_she_had_to(voice)

    assert not _wait_for_hot_window_active(listener)
    assert listener.echo_detector.last_sound_time
    assert _in_turn(published) == [THINKING, DICTATING, SPEAKING, DICTATING]

    listener.dictation_ended()
    assert _shown() == IDLE


def test_a_stop_read_once_he_dictates_leaves_the_dictation_shown(listener, voice):  # noqa: F811
    """He says it, then holds the key, and Whisper gets to it after that."""
    voice.hold_playback = True
    _he_asks(listener, _engine(reply=_REPLY))
    assert _wait_for(lambda: voice.heard == [_REPLY])

    listener.dictation_started()
    listener._process_transcript("stop", utterance_energy=0.02)

    assert _wait_for(lambda: voice.aborted), "she was not stopped"
    assert _shown() == DICTATING


def test_a_dictation_ends_on_the_question_he_was_asking(listener):  # noqa: F811
    _he_calls_her(listener)
    listener.dictation_started()

    listener.dictation_ended()

    assert _shown() == LISTENING


def test_a_dictation_ends_on_the_question_he_asks_while_she_thinks(listener):  # noqa: F811
    shown = []

    def engine(*_args, **_kwargs):
        _he_calls_her(listener)
        listener.dictation_started()
        listener.dictation_ended()
        shown.append(_shown())

    _he_asks(listener, engine)

    assert shown == [LISTENING]


@pytest.mark.parametrize("he_stopped_her", [
    pytest.param(False, id="first-thing"), pytest.param(True, id="after-a-stop")])
def test_a_dictation_ends_on_what_she_is_saying(listener, voice, he_stopped_her):  # noqa: F811
    voice.hold_playback = True
    if he_stopped_her:
        _he_asks(listener, _engine(reply=_REPLY))
        assert _wait_for(lambda: voice.heard == [_REPLY])
        listener._process_transcript("stop", utterance_energy=0.02)
    listener.enqueue_reply(_REMINDER)
    assert _wait_for(lambda: voice.heard[-1:] == [_REMINDER])
    listener.dictation_started()

    listener.dictation_ended()

    assert _shown() == SPEAKING


def test_a_dictation_ends_on_what_she_says_over_his_question(listener, voice):  # noqa: F811
    voice.hold_playback = True
    listener.enqueue_reply(_REMINDER)
    assert _wait_for(lambda: voice.heard == [_REMINDER])
    _he_calls_her(listener)
    listener.dictation_started()

    listener.dictation_ended()

    assert _shown() == SPEAKING


def test_a_dictation_ends_on_the_answer_she_prepares(listener):  # noqa: F811
    shown = []

    def engine(*_args, **_kwargs):
        listener.dictation_started()
        listener.dictation_ended()
        shown.append(_shown())

    _he_asks(listener, engine)

    assert shown == [THINKING]
    assert _shown() == IDLE, "the answer that came to nothing left its state behind"


@pytest.mark.parametrize("still_saying_it, on", [
    pytest.param(True, SPEAKING, id="saying-it"), pytest.param(False, THINKING, id="said")])
def test_a_dictation_ends_on_the_answer_she_has_begun(
        listener, voice, still_saying_it, on):  # noqa: F811
    """The model writes on after its first sentence."""
    shown = []

    def engine(*_args, on_token=None, **_kwargs):
        voice.hold_playback = still_saying_it
        on_token(f"{_ANNOUNCED} ")
        assert _wait_for(lambda: voice.heard == [_ANNOUNCED])
        if not still_saying_it:
            _she_has_said_all_she_had_to(voice)
        listener.dictation_started()
        listener.dictation_ended()
        shown.append(_shown())
        return f"{_ANNOUNCED} {_REPLY}"

    _he_asks(listener, engine)

    assert shown == [on]


def test_a_dictation_ends_idle_over_an_answer_he_stopped(
        listener, voice, her_voice_waits):  # noqa: F811
    """Her engine takes a moment to notice a stop, and says until then that
    she is speaking."""
    _he_asks(listener, _engine(reply=_REPLY))
    assert voice.entered.wait(WAIT)
    listener._process_transcript("stop", utterance_energy=0.02)
    assert voice.engine.is_speaking()
    listener.dictation_started()

    listener.dictation_ended()

    assert _shown() == IDLE


def test_a_dictation_that_ends_as_her_turn_does_ends_idle(listener, monkeypatch):  # noqa: F811
    """She has nothing to say, and the thread that ran the turn is not done
    with it yet."""
    monkeypatch.setattr(get_latency_journal(), "flush", listener.dictation_ended)

    def engine(*_args, **_kwargs):
        listener.dictation_started()

    _he_asks(listener, engine)

    assert _shown() == IDLE


class _WhisperOnHold:
    """Hears nothing in what he dictates, once the test lets it read."""

    def __init__(self):
        self.reads, self.may_read = threading.Event(), threading.Event()
        self.may_read.set()

    def transcribe(self, _audio, **_options):
        self.reads.set()
        self.may_read.wait(WAIT)
        return [], None


@pytest.fixture
def dictation(listener, monkeypatch):  # noqa: F811
    """The dictation engine as the daemon starts it, over a stand-in for the
    keyboard, the microphone and Whisper. The microphone hears half a second
    of silence as it opens."""
    from jarvis.dictation import dictation_engine

    def opens(*_args, callback, **_kwargs):
        stream, silence = MagicMock(), np.zeros((8000, 1), dtype=np.float32)
        stream.start.side_effect = lambda: callback(silence, len(silence), None, None)
        return stream, 16000, 1

    monkeypatch.setattr(dictation_engine, "pynput_keyboard", MagicMock())
    monkeypatch.setattr(dictation_engine, "_play_beep", lambda _wav: None)
    monkeypatch.setattr(dictation_engine, "sd", MagicMock())
    monkeypatch.setattr(dictation_engine, "open_input_stream", opens)
    listener.model, listener.cfg.dictation_hotkey = _WhisperOnHold(), "ctrl+shift+d"
    listener._whisper_backend = "faster-whisper"
    dictation = daemon.start_dictation(listener.cfg, listener)
    yield dictation
    listener.model.may_read.set()
    dictation.stop()


def _she_hears(listener):  # noqa: F811
    """Whether a block of her microphone reaches her ears."""
    listener._on_audio(np.zeros((320, 1), dtype=np.float32), 320, None, None)
    return not listener._audio_q.empty()


def test_the_key_he_holds_closes_her_window_until_his_words_are_pasted(
        listener, dictation, published):  # noqa: F811
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)

    dictation._start_recording()
    assert _wait_for(lambda: dictation._stream is not None)
    assert _shown() == DICTATING
    assert not listener.state_manager.is_hot_window_active()
    dictation._stop_recording()

    assert _wait_for(lambda: published[-1] == IDLE), f"she is shown {published[-1].value}"
    assert _in_turn(published) == [LISTENING, DICTATING, PASTING, IDLE]


def test_she_hears_again_after_a_key_pressed_in_vain_as_his_words_are_read(
        listener, dictation, published, monkeypatch):  # noqa: F811
    """His microphone was unplugged since: the press is refused."""
    from jarvis.dictation import dictation_engine

    listener.model.may_read.clear()
    dictation._start_recording()
    assert _wait_for(lambda: dictation._stream is not None)
    dictation._stop_recording()
    assert listener.model.reads.wait(WAIT)

    monkeypatch.setattr(dictation_engine.sd, "query_devices",
                        MagicMock(side_effect=OSError("Error querying device -1")))
    dictation._voice_device = "MSI GV60"
    dictation._start_recording()
    assert _wait_for(lambda: not dictation.is_recording), "the press was not refused"
    assert _shown() == PASTING
    assert not _she_hears(listener)
    assert not daemon._nothing_in_hand(), "new code would cut his words off"

    listener.model.may_read.set()
    assert _wait_for(lambda: published[-1] == IDLE), f"she is shown {published[-1].value}"
    assert _she_hears(listener)
    assert daemon._nothing_in_hand(), "new code would wait for his next dictation"
    assert _in_turn(published) == [DICTATING, PASTING, IDLE]


# ── An utterance that was not for her ──────────────────────────────────
#
# The tune and LISTENING say at once that she has heard something, before the
# judge has read it. When it was not for her, both go.


@pytest.fixture(params=[True, False], ids=["tune-on", "tune-off"])
def he_says_something(request, listener, monkeypatch):  # noqa: F811
    """He says something the judge finds was not for her, now or from
    *began_at*. *meanwhile* runs while the judge is at it."""
    monkeypatch.setattr("jarvis.output.tune_player.TunePlayer", _SilentTune)
    listener.cfg.tune_enabled = request.param

    def says(words, *, began_at=None, meanwhile=lambda: None):
        def judge(*_args, **_kwargs):
            seen.append(_shown())
            meanwhile()
            return _make_judgment(directed=False, aside=True, confidence="high")

        seen, now = [], time.time()
        _install_intent_judge(listener, None).judge.side_effect = judge
        listener._process_transcript(words, utterance_energy=0.02,
                                     utterance_start_time=began_at or now,
                                     utterance_end_time=now + 0.1)
        assert seen == [LISTENING], "nothing showed that she heard him"
        assert not listener.state_manager.is_collecting(), "it was taken for her"

    return says


def test_words_not_for_her_leave_her_window_shown(listener, he_says_something):  # noqa: F811
    """It is open still: he can ask his follow-up."""
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)

    he_says_something("attends, je suis au téléphone")
    assert _shown() == LISTENING

    listener.state_manager.expire_hot_window()
    assert _shown() == IDLE


def test_words_not_for_her_read_once_her_window_is_over_leave_her_idle(
        listener, he_says_something):  # noqa: F811
    """He began them in her window, and Whisper gets to them after it."""
    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)
    began_at = time.time()
    time.sleep(0.05)
    listener.state_manager.expire_hot_window()

    he_says_something("attends, je suis au téléphone", began_at=began_at)

    assert _shown() == IDLE


def test_words_her_window_closes_over_stay_shown_until_they_are_read(
        listener, he_says_something):  # noqa: F811
    """Its time runs out before the judge has said whether they are for her."""
    shown = []

    def its_time_runs_out():
        listener.state_manager.expire_hot_window()
        shown.append(_shown())

    listener.state_manager.schedule_hot_window_activation()
    assert _wait_for(lambda: _shown() == LISTENING)

    he_says_something("attends, je suis au téléphone", meanwhile=its_time_runs_out)

    assert shown == [LISTENING]
    assert _shown() == IDLE, "they were not for her"


def test_her_name_said_of_her_leaves_her_idle(he_says_something):
    he_says_something("jarvis is a cool name")

    assert _shown() == IDLE


def test_words_she_fails_to_read_are_not_shown_after_the_next_ones(
        listener, monkeypatch):  # noqa: F811
    _install_intent_judge(listener, None).judge.side_effect = RuntimeError("the judge broke")
    monkeypatch.setattr(listener, "_read_utterance", lambda: listener._process_transcript(
        "jarvis quel temps fait-il", utterance_energy=0.02))
    with pytest.raises(RuntimeError):
        listener._finalize_utterance()
    assert _shown() == LISTENING

    _he_asks(listener, _engine(reply=None))

    assert _shown() == IDLE


def test_words_not_for_her_leave_a_dictation_shown(listener, he_says_something):  # noqa: F811
    he_says_something("jarvis is a cool name", meanwhile=listener.dictation_started)

    assert _shown() == DICTATING


def test_words_not_for_her_leave_her_thinking(listener, he_says_something):  # noqa: F811
    shown = []

    def engine(*_args, **_kwargs):
        he_says_something("jarvis is a cool name")
        shown.append(_shown())

    _he_asks(listener, engine)

    assert shown == [THINKING]


# ── Her voice cannot say it ────────────────────────────────────────────


def _breaks(voice):
    voice.breaks_on = lambda text: True


_HOWEVER_IT_FAILS = pytest.mark.parametrize("it_fails", [
    pytest.param(lambda voice: voice.lose_the_model(), id="no-model"),
    pytest.param(_breaks, id="the-model-breaks"),
])


@_HOWEVER_IT_FAILS
@pytest.mark.parametrize("voice", ENGINES, indirect=True)
@pytest.mark.parametrize("sentences, rest", [
    pytest.param((), _REPLY, id="said-whole"),
    pytest.param((_ANNOUNCED,), _REPLY, id="said-as-it-comes"),
    pytest.param((_ANNOUNCED, _REPLY), "", id="all-of-it-said-as-it-comes"),
])
def test_an_answer_she_cannot_say_ends_idle(
        listener, voice, published, it_fails, sentences, rest):  # noqa: F811
    """No window opens on it: he has heard nothing to follow up on."""
    it_fails(voice)

    _he_asks(listener, _engine(*sentences, reply=" ".join((*sentences, rest)).strip()))
    _she_has_said_all_she_had_to(voice)

    assert voice.heard == []
    assert not _wait_for_hot_window_active(listener)
    assert _in_turn(published) == [THINKING, SPEAKING, IDLE]


def test_a_reminder_she_cannot_say_ends_idle_and_stays_owed(listener, voice, published):  # noqa: F811
    said = []
    voice.lose_the_model()

    listener.enqueue_reply(_REMINDER, on_spoken=lambda: said.append(_REMINDER))

    assert _wait_for(lambda: published[-1:] == [IDLE]), "she is still shown speaking"
    assert _in_turn(published) == [SPEAKING, IDLE]
    assert said == []


@pytest.mark.parametrize("lost, opens", [
    pytest.param(_ANNOUNCED, True, id="the-first"),
    pytest.param(_REPLY, False, id="the-last"),
])
def test_a_window_opens_on_an_answer_whose_end_he_heard(
        listener, voice, published, lost, opens):  # noqa: F811
    """A sentence her voice cannot say costs that sentence. The last one is
    what he would follow up on."""
    voice.breaks_on = lambda text: text == lost

    _he_asks(listener, _engine(_ANNOUNCED, _REPLY, reply=f"{_ANNOUNCED} {_REPLY}"))
    _she_has_said_all_she_had_to(voice)

    assert _wait_for_hot_window_active(listener) == opens
    listener.state_manager.expire_hot_window()
    assert _shown() == IDLE


def test_the_mark_that_closes_an_answer_may_make_no_sound(listener, voice):  # noqa: F811
    """« Avec plaisir ! » is said once its words are."""
    voice.breaks_on = lambda text: not any(map(str.isalnum, text))

    _he_asks(listener, _engine("« Avec plaisir !", reply="« Avec plaisir ! »"))

    assert _wait_for_hot_window_active(listener, timeout=WAIT)


@_HE_STARTS
def test_a_voice_that_fails_leaves_alone_what_he_has_started(
        listener, voice, her_voice_waits, he_starts):  # noqa: F811
    pause = voice.pause

    def breaks():
        pause()
        raise RuntimeError("the model broke")

    voice.pause = breaks
    _he_asks(listener, _engine(reply=_REPLY))
    assert voice.entered.wait(WAIT)
    he_starts(listener)
    started = _shown()

    her_voice_waits.set()
    _she_has_said_all_she_had_to(voice)

    assert voice.heard == []
    assert _shown() == started


@pytest.mark.parametrize("window", [
    pytest.param(True, id="a-window"),
    pytest.param(False, id="no-window"),
])
def test_an_answer_that_leaves_her_nothing_to_say_aloud_ends_idle(
        listener, voice, published, window):  # noqa: F811
    """He reads it on the console, and she never begins to speak."""
    listener.cfg.hot_window_enabled = window

    _he_asks(listener, _engine(reply="```\n```"))
    _she_has_said_all_she_had_to(voice)
    if window:
        assert _wait_for(lambda: published[-1] == LISTENING), "no window opened"
        listener.state_manager.expire_hot_window()

    assert voice.synthesised == []
    assert SPEAKING not in published
    assert _wait_for(lambda: published[-1] == IDLE), f"she is shown {published[-1].value}"


def test_a_blank_answer_ends_idle(listener, voice):  # noqa: F811
    _he_asks(listener, _engine(reply=" \n"))
    _she_has_said_all_she_had_to(voice)

    assert voice.synthesised == []
    assert not _wait_for_hot_window_active(listener)
    assert _shown() == IDLE


# ── What a restart for new code goes by ────────────────────────────────


def test_new_code_does_not_wait_on_a_voice_that_failed(listener, voice):  # noqa: F811
    voice.lose_the_model()

    _he_asks(listener, _engine(reply=_REPLY))
    _she_has_said_all_she_had_to(voice)

    assert daemon._nothing_in_hand()


def test_new_code_waits_for_the_end_of_a_dictation(listener, voice, tune):  # noqa: F811
    """Whatever ends meanwhile: a window, a turn, what she was saying."""
    listener.state_manager.hot_window_seconds = 0.1
    listener.state_manager.schedule_hot_window_activation()
    listener.dictation_started()
    time.sleep(0.3)
    assert not daemon._nothing_in_hand(), "her window let it go"

    _he_asks(listener, _engine(reply=_REPLY))
    _she_has_said_all_she_had_to(voice)
    assert not daemon._nothing_in_hand(), "her answer let it go"

    listener.dictation_ended()
    assert daemon._nothing_in_hand()
