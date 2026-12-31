"""A turn the reply engine ends without a reply.

The engine fails (its provider cannot be reached, say), or it ends the turn on
nothing, as when the model dismisses the conversation with the `stop` tool.
She may have said a sentence or two of it by then, since she speaks each one
as the model closes it.

For a failure she apologises, and the apology goes the way her replies go
(`output/streaming.spec.md`, "Failure"): said whole, in the voice of the
language he asked in, known as her own words when it comes back through the
microphone, and followed by the window in which he can ask again without her
name. When that fails too, no window follows, or a television would keep her
apologising for as long as the provider is down. Nothing follows a dismissal.

However it ends, she ends up idle: an engine that stops speaking publishes
nothing, so a state left on SPEAKING would show her talking until his next
question.

Her voice here is a real speech engine over a stand-in for its model and its
speakers: its queue, its callbacks and the state it publishes are its own.
"""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from itertools import groupby
from unittest.mock import patch

import pytest

from jarvis.reply import engine as reply_engine
from jarvis.state import JarvisState, get_jarvis_state

from test_a_stop_word_stops_the_whole_reply import _piper_rig, _speak_and_wait
from test_elle_entend_pendant_qu_elle_reflechit import WAIT, _settled, _wait_for
from test_hot_window_input import (
    _console_says_heard_as_her_echo,
    _create_listener,
    _install_intent_judge,
    _SilentTune,
    _wait_for_hot_window_active,
)

_ANNOUNCED = "Je vérifie la météo de demain."


@pytest.fixture
def voice(monkeypatch, tmp_path):
    rig = _piper_rig(monkeypatch, tmp_path, publishes=True)
    rig.start_worker()
    yield rig
    rig.close()


@pytest.fixture
def console():
    with patch("builtins.print") as mock_print:
        yield mock_print


@pytest.fixture
def published(monkeypatch):
    """Every state published, in order."""
    manager, states = get_jarvis_state(), []
    publish = manager.set_state

    def set_state(state):
        states.append(state)
        publish(state)

    monkeypatch.setattr(manager, "set_state", set_state)
    return states


@pytest.fixture
def listener(voice, console, published):
    """He speaks French to it, and its reply thread runs. A window it opens
    outlasts the test, unless the test closes it."""
    listener, _ = _create_listener(hot_window_seconds=WAIT, echo_tolerance=0.05)
    listener.tts = voice.engine
    listener._last_detected_language = "fr"
    listener._start_replies()
    yield listener
    listener.stop()


@pytest.fixture
def tune(listener):
    """The thinking tune, playing since he asked, as it does by default."""
    listener._tune_player = tune = _SilentTune()
    tune.start_tune()
    return tune


def _engine(*sentences, reply=None, fails=False):
    """A reply engine that writes *sentences*, then fails or returns *reply*."""
    def run(*_args, on_token=None, **_kwargs):
        for sentence in sentences:
            on_token(f"{sentence} ")
        if fails:
            raise ConnectionError("the provider cannot be reached")
        return reply
    return run


def _he_asks(listener, engine, query="quel temps fera-t-il demain"):
    """One turn, until the reply thread is done with it. Her voice may still
    have some of it to say."""
    with patch("jarvis.reply.engine.run_reply_engine", side_effect=engine):
        listener._hand_over(query)
        assert _settled(listener)


def _the_room_asks(listener, words, engine):
    """*words* are said in the room while her window is open, and pass for
    his question."""
    now = time.time()
    listener._process_transcript(words, utterance_energy=0.02,
                                 utterance_start_time=now, utterance_end_time=now + 0.1)
    assert listener.state_manager.is_collecting(), "she took them for nothing of his"
    _he_asks(listener, engine, listener.state_manager.clear_collection())


def _she_has_said_all_she_had_to(voice):
    assert _speak_and_wait(voice.engine, "")


def _her_apology(listener, voice):
    """What she says of a failure."""
    _he_asks(listener, _engine(fails=True))
    _she_has_said_all_she_had_to(voice)
    assert len(voice.heard) == 1, "a failure is told in one go"
    return voice.heard.pop()


def _in_turn(states):
    return [state for state, _ in groupby(states)]


def _he_calls_her(listener):
    listener.state_manager.start_collection("")


def _he_dictates(listener):
    listener.dictation_started()


_A_REPLY_OR_A_FAILURE = pytest.mark.parametrize("engine", [
    pytest.param(_engine(reply="Il fera douze degrés."), id="a-reply"),
    pytest.param(_engine(fails=True), id="a-failure"),
])


# ── The engine fails ───────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize("engine", [
    pytest.param(_engine(_ANNOUNCED, reply="Il fera douze degrés."), id="a-reply"),
    pytest.param(_engine(fails=True), id="a-failure"),
    pytest.param(_engine(_ANNOUNCED, fails=True), id="a-failure-after-a-sentence"),
])
def test_he_can_answer_her_apology_as_he_can_a_reply(listener, published, engine):
    """The window opens once she has said it, and closes on idle."""
    _he_asks(listener, engine)
    assert _wait_for(lambda: published[-1] == JarvisState.LISTENING), (
        f"she is still shown {published[-1].value}")

    listener.state_manager.expire_hot_window()

    assert _in_turn(published) == [
        JarvisState.THINKING, JarvisState.SPEAKING, JarvisState.LISTENING, JarvisState.IDLE]


@pytest.mark.unit
def test_the_room_does_not_keep_her_apologising(listener, voice, published):
    """What is said in her window can pass for his question, and does while
    the intent judge is out of reach with the provider."""
    _install_intent_judge(listener, None)
    _he_asks(listener, _engine(fails=True))
    assert _wait_for_hot_window_active(listener, timeout=WAIT)

    _the_room_asks(listener, "et voici la page des sports", _engine(fails=True))
    _she_has_said_all_she_had_to(voice)

    assert len(voice.heard) == 2, "each failure is told"
    assert published[-1] == JarvisState.IDLE
    assert not _wait_for_hot_window_active(listener)


@pytest.mark.unit
def test_the_window_comes_back_once_the_engine_gets_through_a_turn(listener, voice):
    for fails, opens in ((True, True), (True, False), (True, False), (False, True), (True, True)):
        _he_asks(listener, _engine(reply="Il fera douze degrés.", fails=fails))
        _she_has_said_all_she_had_to(voice)

        assert _wait_for_hot_window_active(listener, timeout=WAIT if opens else 0.5) == opens
        listener.state_manager.expire_hot_window()


@pytest.mark.unit
def test_a_failure_is_told_as_every_turn_without_an_answer(listener, voice):
    """An engine that fails, or that gets nothing from its model, is one
    thing to him: she has no answer."""
    assert _her_apology(listener, voice) == reply_engine.NO_ANSWER_REPLY


@pytest.mark.unit
def test_her_apology_coming_back_is_not_taken_for_him(listener, voice, console):
    """The microphone hears it in the window it opens: words she is not
    known to have said would be his next question."""
    apology = _her_apology(listener, voice)
    assert _wait_for_hot_window_active(listener, timeout=WAIT)

    now = time.time()
    listener._process_transcript(apology, utterance_energy=0.01,
                                 utterance_start_time=now - 0.1, utterance_end_time=now)

    assert not listener.state_manager.is_collecting(), "she took her apology for his question"
    assert _console_says_heard_as_her_echo(console, apology)


@pytest.mark.unit
def test_a_sentence_said_before_the_failure_is_still_known_as_hers(listener, voice):
    """It may be playing still when the apology is queued behind it."""
    apology = _her_apology(listener, voice)

    _he_asks(listener, _engine(_ANNOUNCED, fails=True))

    assert listener.echo_detector.her_reply_as_said == f"{_ANNOUNCED} {apology}"


@pytest.mark.unit
def test_what_she_had_said_takes_nothing_from_her_apology(listener, voice):
    """Not even the words it is made of: a reply is finished from what was
    said of it, and the apology is no part of the reply that failed."""
    apology = _her_apology(listener, voice)

    _he_asks(listener, _engine(apology, fails=True))
    _she_has_said_all_she_had_to(voice)

    assert " ".join(voice.heard) == f"{apology} {apology}"


@pytest.mark.unit
def test_her_apology_is_said_in_the_voice_of_the_language_he_asked_in(listener, voice):
    """Something else heard while the engine worked does not move it."""
    def engine(*_args, **_kwargs):
        listener._last_detected_language = "en"
        raise ConnectionError("the provider cannot be reached")

    _he_asks(listener, engine)
    _she_has_said_all_she_had_to(voice)

    assert voice.languages == ["fr"]


@pytest.mark.unit
def test_nothing_is_said_of_a_failure_once_he_stopped_her(listener, voice, published):
    def engine(*_args, **_kwargs):
        listener._process_transcript("stop", utterance_energy=0.01)
        raise ConnectionError("the provider cannot be reached")

    _he_asks(listener, engine)
    _she_has_said_all_she_had_to(voice)

    assert voice.synthesised == []
    assert published[-1] == JarvisState.IDLE


@pytest.mark.unit
def test_a_stop_as_his_question_reaches_the_engine_ends_idle(
        listener, voice, published, monkeypatch):
    """The stop publishes idle first, and THINKING lands behind it."""
    manager = get_jarvis_state()
    manager.set_state(JarvisState.LISTENING)
    publish = manager.set_state

    def set_state(state):
        if state == JarvisState.THINKING:
            listener._process_transcript("stop", utterance_energy=0.01)
        publish(state)

    monkeypatch.setattr(manager, "set_state", set_state)

    _he_asks(listener, _engine(reply="Il fera douze degrés."))
    _she_has_said_all_she_had_to(voice)

    assert voice.synthesised == []
    assert _in_turn(published) == [
        JarvisState.LISTENING, JarvisState.IDLE, JarvisState.THINKING, JarvisState.IDLE]


@pytest.mark.unit
def test_a_failure_after_a_stop_leaves_his_dictation_shown(listener, published):
    """He stops her, then dictates while the engine is still at it."""
    def engine(*_args, **_kwargs):
        listener._process_transcript("stop", utterance_energy=0.01)
        _he_dictates(listener)
        raise ConnectionError("the provider cannot be reached")

    _he_asks(listener, engine)

    assert published[-1] == JarvisState.DICTATING


# ── Nothing follows what she says, or nothing is said ──────────────────


@pytest.mark.unit
@_A_REPLY_OR_A_FAILURE
def test_with_the_hot_window_off_a_turn_ends_idle(listener, voice, published, engine):
    """No window opens to move the state on once she has spoken, and when she
    stopped is known all the same."""
    listener.cfg.hot_window_enabled = False

    _he_asks(listener, engine)
    _she_has_said_all_she_had_to(voice)

    assert _in_turn(published) == [
        JarvisState.THINKING, JarvisState.SPEAKING, JarvisState.IDLE]
    assert listener.echo_detector.last_sound_time


@pytest.mark.unit
@_A_REPLY_OR_A_FAILURE
def test_with_no_voice_a_turn_ends_idle(listener, voice, published, engine):
    """The console says it, and nothing will be spoken to move the state on."""
    voice.engine.enabled = False

    _he_asks(listener, engine)

    assert published[-1] == JarvisState.IDLE


# ── The engine ends the turn on nothing ────────────────────────────────
#
# He dismisses her, and the model calls the `stop` tool. The reply engine is
# itself here, over a stand-in for the model.


# The model ends on the last sentence, and nothing says that it is over: the
# streamer holds it, and a text written before a tool call is no reply.
_GOODBYE, _HELD = ["D'accord, je te laisse.", "Passe une bonne soirée."], "À demain !"


@pytest.fixture
def dismiss(listener, voice, mock_config, db, dialogue_memory):
    """He dismisses her: one turn, until the reply thread is done with it.
    The model writes *sentences*, then *meanwhile* comes before it calls the
    tool. Her voice stays on her first word until `voice.gate` is set."""
    mock_config.tune_enabled = False
    mock_config.hot_window_enabled, mock_config.hot_window_seconds = True, WAIT
    listener.cfg, listener.db, listener.dialogue_memory = mock_config, db, dialogue_memory
    voice.gate = threading.Event()

    def turn(*sentences, meanwhile=lambda: None):
        def model(*_args, on_token=None, **_kwargs):
            text = " ".join(sentences)
            if text:
                on_token(text)
                assert voice.entered.wait(WAIT), "she never began to say it"
            meanwhile()
            return {"message": {"role": "assistant", "content": text, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "stop", "arguments": {}}}]}}

        with ExitStack() as stack:
            for stand_in in (
                patch("jarvis.reply.engine.plan_query", return_value=[]),
                patch("jarvis.reply.engine.extract_search_params_for_memory", return_value={}),
                patch("jarvis.reply.engine.select_tools", return_value=["stop"]),
                patch("jarvis.reply.engine.chat_with_messages", side_effect=model),
            ):
                stack.enter_context(stand_in)
            listener._hand_over("c'est bon, merci, bonne soirée")
            assert _settled(listener)

    yield turn
    voice.gate.set()


@pytest.mark.unit
def test_a_dismissal_she_says_nothing_of_ends_idle(dismiss, tune, published):
    dismiss()

    assert not tune.playing
    assert _in_turn(published) == [JarvisState.THINKING, JarvisState.IDLE]


@pytest.mark.unit
@pytest.mark.parametrize("he_starts, tune_plays_on", [
    pytest.param(_he_calls_her, True, id="a-question"),
    pytest.param(_he_dictates, False, id="a-dictation"),
])
@pytest.mark.parametrize("sentences", [
    pytest.param((), id="nothing-said"),
    pytest.param((*_GOODBYE, _HELD), id="a-goodbye"),
])
def test_a_dismissal_leaves_alone_what_he_has_started(
        listener, dismiss, tune, sentences, he_starts, tune_plays_on):
    """While the engine worked on it: she is not shown idle in the middle of
    his question, and the tune is his question's by then."""
    started = []

    def he_goes_on():
        he_starts(listener)
        started.append(get_jarvis_state().state)

    dismiss(*sentences, meanwhile=he_goes_on)

    assert [get_jarvis_state().state] == started
    assert tune.playing == tune_plays_on


@pytest.mark.unit
def test_a_question_waiting_its_turn_keeps_the_tune(listener, dismiss, tune):
    """It plays until she has done with that one too."""
    playing = []

    def he_asks_again():
        if not playing:
            listener._hand_over("quelle heure est-il")
        playing.append(tune.playing)

    dismiss(meanwhile=he_asks_again)

    assert playing == [True, True]
    assert not tune.playing


@pytest.fixture
def dismissing(listener, voice, tune, dismiss):
    """She is on the first word of her goodbye when the engine has ended the
    turn."""
    dismiss(*_GOODBYE, _HELD)
    return listener


@pytest.mark.unit
def test_she_ends_idle_once_her_goodbye_is_said(dismissing, voice, tune, published):
    """Not before, and no window opens on it: he dismissed her."""
    assert not tune.playing
    assert get_jarvis_state().state == JarvisState.SPEAKING

    voice.gate.set()
    assert _wait_for(lambda: voice.heard == _GOODBYE), voice.heard

    assert _wait_for(lambda: published[-1] == JarvisState.IDLE), (
        f"she is still shown {published[-1].value}")
    assert not _wait_for_hot_window_active(dismissing)
    assert _in_turn(published) == [
        JarvisState.THINKING, JarvisState.SPEAKING, JarvisState.IDLE]


@pytest.mark.unit
def test_the_end_of_her_goodbye_is_known(dismissing, voice):
    """What is heard later is weighed against when she stopped speaking."""
    assert not dismissing.echo_detector.last_sound_time

    voice.gate.set()

    assert _wait_for(lambda: dismissing.echo_detector.last_sound_time)


@pytest.mark.unit
@pytest.mark.parametrize("he_starts", [
    pytest.param(_he_calls_her, id="a-question"),
    pytest.param(_he_dictates, id="a-dictation"),
])
def test_the_end_of_her_goodbye_leaves_alone_what_he_has_started(
        listener, voice, dismiss, he_starts):
    """Over the last sentence of it."""
    dismiss(_GOODBYE[0], _HELD)
    he_starts(listener)
    started = get_jarvis_state().state

    voice.gate.set()
    _she_has_said_all_she_had_to(voice)

    assert voice.heard == _GOODBYE[:1]
    assert get_jarvis_state().state == started


@pytest.mark.unit
@pytest.mark.parametrize("he_starts", [
    pytest.param(_he_calls_her, id="a-question"),
    pytest.param(_he_dictates, id="a-dictation"),
])
def test_she_is_not_shown_idle_while_he_is_still_at_it(dismissing, voice, published, he_starts):
    """Her next sentence shows her speaking again, over what he has started.
    Idle at the end of it would let a restart for new code cut him off."""
    he_starts(dismissing)

    voice.gate.set()
    _she_has_said_all_she_had_to(voice)

    assert voice.heard == _GOODBYE
    assert JarvisState.IDLE not in published


@pytest.mark.unit
def test_she_is_shown_thinking_of_what_he_asks_next(dismissing, voice, monkeypatch):
    """Her voice stops a moment before it reports the end of her goodbye, and
    his next question, which only waits for it to stop, can be with the engine
    by then."""
    with_the_engine, seen = threading.Event(), {}
    quiet_tail = voice.engine.quiet_tail

    def reports_late():
        with_the_engine.wait(WAIT)
        return quiet_tail()

    def engine(*_args, **_kwargs):
        seen["her goodbye had ended"] = bool(dismissing.echo_detector.last_sound_time)
        with_the_engine.set()
        _she_has_said_all_she_had_to(voice)
        seen["state"] = get_jarvis_state().state

    monkeypatch.setattr(voice.engine, "quiet_tail", reports_late)
    voice.gate.set()
    assert _wait_for(lambda: voice.heard == _GOODBYE), voice.heard

    _he_asks(dismissing, engine)

    assert seen == {"her goodbye had ended": False, "state": JarvisState.THINKING}
