"""A turn the reply engine ends without a reply.

The engine fails (its provider cannot be reached, say), or it ends the turn on
nothing, as when the model dismisses the conversation with the `stop` tool.
She may have said a sentence or two of it by then, since she speaks each one
as the model closes it.

For a failure she apologises, and the apology goes the way her replies go
(`output/streaming.spec.md`, "Failure"): said whole, in the voice of the
language he asked in, known as her own words when it comes back through the
microphone, and followed by the window in which he can ask again without her
name. Nothing follows a dismissal. Either way she ends up idle: an engine
that stops speaking publishes nothing, so a state left on SPEAKING would show
her talking until his next question.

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

from jarvis.output import tts as tts_module
from jarvis.state import JarvisState, get_jarvis_state

from test_a_stop_word_stops_the_whole_reply import _piper_rig
from test_elle_entend_pendant_qu_elle_reflechit import WAIT, _settled, _wait_for
from test_hot_window_input import (
    _console_says_heard_as_her_echo,
    _create_listener,
    _wait_for_hot_window_active,
)

_WINDOW = 0.3
_ANNOUNCED = "Je vérifie la météo de demain."


@pytest.fixture
def voice(monkeypatch, tmp_path):
    publish = tts_module.PiperTTS._notify_speaking_state
    rig = _piper_rig(monkeypatch, tmp_path)
    monkeypatch.setattr(tts_module.PiperTTS, "_notify_speaking_state", publish)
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
    """He speaks French to it, and its reply thread runs."""
    listener, _ = _create_listener(hot_window_seconds=_WINDOW, echo_tolerance=0.05)
    listener.tts = voice.engine
    listener._last_detected_language = "fr"
    listener._start_replies()
    yield listener
    listener.stop()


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


def _she_has_said_all_she_had_to(voice):
    said = threading.Event()
    voice.engine.speak("", completion_callback=said.set)
    assert said.wait(WAIT)


def _her_apology(listener, voice):
    """What she says of a failure. Its wording is not what is tested here."""
    _he_asks(listener, _engine(fails=True))
    _she_has_said_all_she_had_to(voice)
    assert len(voice.heard) == 1, "a failure is told in one go"
    return voice.heard.pop()


def _in_turn(states):
    return [state for state, _ in groupby(states)]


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

    assert _wait_for(lambda: published[-1] == JarvisState.IDLE), (
        f"she is still shown {published[-1].value}")
    assert _in_turn(published) == [
        JarvisState.THINKING, JarvisState.SPEAKING, JarvisState.LISTENING, JarvisState.IDLE]


@pytest.mark.unit
def test_her_apology_coming_back_is_not_taken_for_him(listener, voice, console):
    """The microphone hears it in the window it opens: words she is not
    known to have said would be his next question."""
    listener.cfg.hot_window_seconds = WAIT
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
def test_her_apology_is_said_in_the_language_he_asked_in(listener, voice):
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
@pytest.mark.parametrize("engine", [
    pytest.param(_engine(reply="Il fera douze degrés."), id="a-reply"),
    pytest.param(_engine(fails=True), id="a-failure"),
])
def test_with_no_voice_a_turn_ends_idle(listener, voice, published, engine):
    """The console says it, and nothing will be spoken to move the state on."""
    voice.engine.enabled = False

    _he_asks(listener, engine)

    assert published[-1] == JarvisState.IDLE


# ── The engine ends the turn on nothing ────────────────────────────────


_GOODBYE = ["D'accord, je te laisse.", "Passe une bonne soirée."]


@pytest.fixture
def dismissing(listener, voice, mock_config, db, dialogue_memory):
    """He dismisses her, and the model says goodbye before it calls the
    `stop` tool: the reply engine itself, over a stand-in for the model. Her
    voice is still on her first word when the engine has ended the turn."""
    def goodbye(*_args, on_token=None, **_kwargs):
        on_token(" ".join(_GOODBYE) + " ")
        return {"message": {"role": "assistant", "content": " ".join(_GOODBYE), "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "stop", "arguments": {}}}]}}

    mock_config.tune_enabled = False
    mock_config.hot_window_enabled, mock_config.hot_window_seconds = True, _WINDOW
    listener.cfg, listener.db, listener.dialogue_memory = mock_config, db, dialogue_memory
    voice.gate = threading.Event()
    with ExitStack() as stack:
        for stand_in in (
            patch("jarvis.reply.engine.plan_query", return_value=[]),
            patch("jarvis.reply.engine.extract_search_params_for_memory", return_value={}),
            patch("jarvis.reply.engine.select_tools", return_value=["stop"]),
            patch("jarvis.reply.engine.chat_with_messages", side_effect=goodbye),
        ):
            stack.enter_context(stand_in)
        listener._hand_over("c'est bon, merci, bonne soirée")
        assert voice.entered.wait(WAIT), "she never began to say goodbye"
        assert _settled(listener)
    yield listener
    voice.gate.set()


@pytest.mark.unit
def test_she_ends_idle_once_her_goodbye_is_said(dismissing, voice, published):
    """No window opens on it: he dismissed her."""
    voice.gate.set()
    assert _wait_for(lambda: voice.heard == _GOODBYE), voice.heard

    assert _wait_for(lambda: published[-1] == JarvisState.IDLE), (
        f"she is still shown {published[-1].value}")
    assert not _wait_for_hot_window_active(dismissing)
    assert JarvisState.LISTENING not in published


@pytest.mark.unit
def test_the_end_of_her_goodbye_is_known(dismissing, voice):
    """What is heard later is weighed against when she stopped speaking."""
    assert not dismissing.echo_detector.last_sound_time

    voice.gate.set()

    assert _wait_for(lambda: dismissing.echo_detector.last_sound_time)


def _he_calls_her(listener):
    listener.state_manager.start_collection("")


def _he_dictates(listener):
    listener._dictation_active = True
    get_jarvis_state().set_state(JarvisState.DICTATING)


@pytest.mark.unit
@pytest.mark.parametrize("he_starts", [_he_calls_her, _he_dictates],
                         ids=["a-question", "a-dictation"])
def test_she_is_not_shown_idle_while_he_has_started_something_else(
        dismissing, voice, published, he_starts):
    """Over her goodbye, which ends meanwhile."""
    he_starts(dismissing)

    voice.gate.set()
    assert _wait_for(lambda: voice.heard == _GOODBYE), voice.heard
    _she_has_said_all_she_had_to(voice)

    assert published[-1] != JarvisState.IDLE


@pytest.mark.unit
def test_she_is_shown_thinking_of_what_he_asks_next(dismissing, voice, monkeypatch):
    """Her voice stops a moment before it reports the end of her goodbye, and
    his next question, which only waits for it to stop, can be with the engine
    by then."""
    with_the_engine, shown = threading.Event(), []
    quiet_tail = voice.engine.quiet_tail

    def reports_late():
        with_the_engine.wait(WAIT)
        return quiet_tail()

    def engine(*_args, **_kwargs):
        with_the_engine.set()
        _she_has_said_all_she_had_to(voice)
        shown.append(get_jarvis_state().state)

    monkeypatch.setattr(voice.engine, "quiet_tail", reports_late)
    voice.gate.set()
    assert _wait_for(lambda: voice.heard == _GOODBYE), voice.heard

    _he_asks(dismissing, engine)

    assert shown == [JarvisState.THINKING]
