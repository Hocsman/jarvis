"""A question she asks before acting, when her voice does not say it.

Before a call the policy asks about, her reply ends on a question, and the
next thing he says is his answer (`tools/policy.spec.md`, "Asking"). Only what
he says after her question can be one. Said aloud, it was asked at her last
sound (test_elle_entend_pendant_qu_elle_reflechit.py, "Her spoken question").

With her voice off, or unable to say it, he has it from the console and its
card: it was asked when it was shown. What he says from then on answers it,
what he had begun to say before does not, and he can go on talking to her
whatever he does about it. Past its deadline a question takes no answer, and
no turn waits on it.

The reply engine, the gate and her voice are real here. The models are not:
the one that writes her replies, the one that reads his answer, and the one
her voice is made with.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import patch

import pytest

from jarvis.tools.base import Tool
from jarvis.tools.confirmation import GRANTED, UNCLEAR
from jarvis.tools.policy import ToolPolicy
from jarvis.tools.types import ToolExecutionResult

from test_a_stop_word_stops_the_whole_reply import (
    ENGINES,
    _chatterbox_rig,
    _kokoro_rig,
    _kyutai_rig,
    _piper_rig,
    _speak_and_wait,
)
from test_a_turn_without_a_reply import console, listener, published  # noqa: F401  (fixtures)
from test_elle_entend_pendant_qu_elle_reflechit import WAIT, _settled, _wait_for
from test_hot_window_input import _console_lines, _SilentTune, _wait_for_hot_window_active

pytestmark = pytest.mark.unit

_HE_ASKS = "archive mes photos"


@pytest.fixture
def voice(request, monkeypatch, tmp_path):
    """Her voice, over Piper unless the test names another engine."""
    rigs = {"piper": lambda: _piper_rig(monkeypatch, tmp_path),
            "kokoro": lambda: _kokoro_rig(monkeypatch),
            "chatterbox": lambda: _chatterbox_rig(monkeypatch),
            "kyutai": lambda: _kyutai_rig(monkeypatch)}
    rig = rigs[getattr(request, "param", "piper")]()
    rig.start_worker()
    yield rig
    rig.close()


class _ArchivePhotos(Tool):
    """The tool she asks about: that it ran is a number anyone can read."""

    name, description = "archivePhotos", "Range ses photos dans les archives"
    inputSchema = {"type": "object", "properties": {}}

    def __init__(self):
        self.runs = 0

    def risk_for(self, args):
        return "action"

    def run(self, args, context):
        self.runs += 1
        return ToolExecutionResult(success=True, reply_text="Les photos sont archivées.")


@pytest.fixture
def archive(monkeypatch, listener, mock_config, db, dialogue_memory):
    """The tool, behind the reply engine and the gate. *turns* holds what
    reached the engine, and *before_she_asks* runs while it works on the turn
    she will end on her question."""
    from jarvis.reply import engine
    from jarvis.tools import registry

    tool = _ArchivePhotos()
    tool.turns, tool.before_she_asks = [], lambda: None
    mock_config.voice_debug = mock_config.tune_enabled = False
    mock_config.hot_window_enabled, mock_config.hot_window_seconds = True, WAIT
    listener.cfg, listener.db, listener.dialogue_memory = mock_config, db, dialogue_memory

    run_reply_engine = engine.run_reply_engine

    def a_turn(db, cfg, tts, query, *args, **kwargs):
        tool.turns.append(query)
        if query == _HE_ASKS:
            tool.before_she_asks()
        return run_reply_engine(db, cfg, tts, query, *args, **kwargs)

    def writes_her_reply(*_args, **_kwargs):
        if tool.turns[-1] == _HE_ASKS:
            return {"message": {"content": "", "tool_calls": [
                {"function": {"name": tool.name, "arguments": {}}}]}}
        return {"message": {"content": "Il est midi."}}

    monkeypatch.setitem(registry.BUILTIN_TOOLS, tool.name, tool)
    monkeypatch.setattr(registry, "load_tool_policy",
                        lambda _cfg: ToolPolicy.parse(f"## Demande\n- {tool.name}\n"))
    for name, stand_in in {
        "run_reply_engine": a_turn,
        "plan_query": lambda *_args, **_kwargs: [],
        "extract_search_params_for_memory": lambda *_args, **_kwargs: {},
        "select_tools": lambda *_args, **_kwargs: [tool.name],
        "chat_with_messages": writes_her_reply,
        "read_approval": lambda _cfg, heard: GRANTED if "oui" in heard else UNCLEAR,
    }.items():
        monkeypatch.setattr(engine, name, stand_in)
    return tool


def _she_takes(listener, words, *, began=None, ended=None):
    """*words* reach her, her name first, and she collects them. He says them
    now, or began or ended them earlier (*began* 0: not known)."""
    time.sleep(0.05)  # the clock moves in steps of 16 ms on Windows
    now = time.time()
    listener._process_transcript(
        f"jarvis, {words}", utterance_energy=0.02,
        utterance_start_time=now if began is None else began,
        utterance_end_time=now if ended is None else ended)
    assert listener.state_manager.is_collecting(), f"she did not take \"{words}\""


def _he_says(listener, words, **when):
    """She takes *words*, and hands the turn they end over."""
    _she_takes(listener, words, **when)
    listener._hand_over(listener.state_manager.clear_collection())


def _he_says_and_his_turn_ends(listener, words):
    """Her voice may still have her reply to say."""
    _he_says(listener, words)
    assert _settled(listener), f"no end to \"{words}\""


def _he_says_and_she_is_done(listener, *utterances):
    """Each of them once her voice is done with her reply to the one before."""
    for words in utterances:
        _he_says_and_his_turn_ends(listener, words)
        assert not listener.tts.enabled or _speak_and_wait(listener.tts, ""), (
            f"no end to her reply to \"{words}\"")


def _still_waiting(listener):
    return listener.dialogue_memory.peek_pending() is not None


# ── What keeps her from saying it ──────────────────────────────────────


def _turned_off(voice):
    voice.engine.enabled = False


def _fails(voice):
    """Her model raises on whatever it is asked to say, once the gate of
    *voice* opens if it has one."""
    pause = voice.pause

    def raises():
        pause()
        raise RuntimeError("the model is gone")

    voice.pause = raises


def _has_no_voice(voice):
    voice.engine._voice_for = lambda _language: None


def _has_no_speakers(voice):
    import sounddevice

    def refuses(**_kwargs):
        raise OSError("no output device")

    sounddevice.OutputStream = refuses


def _refuses_the_text(voice):
    speak = voice.engine.speak

    def refuses(text, **kwargs):
        if text:
            raise RuntimeError("can't start new thread")
        speak(text, **kwargs)

    voice.engine.speak = refuses


_UNSAID = [pytest.param(_turned_off, id="voice-off"), pytest.param(_fails, id="voice-fails")]
_SHE_DOES_NOT_SAY_IT = pytest.mark.parametrize("silence", _UNSAID)
_SAID_OR_NOT = pytest.mark.parametrize(
    "silence", [pytest.param(lambda _voice: None, id="voice-on"), *_UNSAID])


# ── What he says next answers her ──────────────────────────────────────


@pytest.mark.parametrize("silence", [
    _turned_off, _fails, _has_no_voice, _has_no_speakers, _refuses_the_text])
def test_his_yes_to_a_question_he_was_shown_runs_what_she_asked_about(
        listener, voice, archive, console, silence):
    silence(voice)
    _he_says_and_she_is_done(listener, _HE_ASKS)
    assert any("🙋" in line for line in _console_lines(console)), "nothing showed her question"
    assert archive.runs == 0

    _he_says_and_she_is_done(listener, "oui")

    assert archive.runs == 1


@pytest.mark.parametrize("voice", ENGINES, indirect=True)
def test_his_yes_is_taken_whichever_engine_could_not_say_the_question(
        listener, voice, archive):
    _fails(voice)

    _he_says_and_she_is_done(listener, _HE_ASKS, "oui")

    assert archive.runs == 1


@_SHE_DOES_NOT_SAY_IT
def test_a_yes_said_a_moment_after_her_name_answers_her(
        listener, voice, archive, silence):
    """One turn holds both, and he began it once he had her question."""
    silence(voice)
    _he_says_and_she_is_done(listener, _HE_ASKS)

    _she_takes(listener, "")
    listener._process_transcript("oui", utterance_energy=0.02,
                                 utterance_start_time=time.time(),
                                 utterance_end_time=time.time())
    listener._hand_over(listener.state_manager.clear_collection())
    assert _settled(listener)

    assert archive.runs == 1


@_SAID_OR_NOT
def test_he_can_go_on_talking_to_her_without_answering(
        listener, voice, archive, silence):
    silence(voice)
    turns = [_HE_ASKS, "quelle heure est-il", "et demain", "merci"]

    _he_says_and_she_is_done(listener, *turns)

    assert archive.turns == turns
    assert archive.runs == 0


@_SHE_DOES_NOT_SAY_IT
def test_a_stop_he_says_later_takes_no_question_away(
        listener, voice, archive, silence):
    """He was shown it. The stop is for the answer he had begun."""
    silence(voice)
    _he_says_and_she_is_done(listener, _HE_ASKS)

    listener.state_manager.start_collection("oui")
    listener._process_transcript("stop", utterance_energy=0.02)
    assert not listener.state_manager.is_collecting()
    _he_says_and_she_is_done(listener, "oui")

    assert archive.runs == 1


def _she_fails_to_say_it(listener, voice):
    says = voice.pause
    _fails(voice)
    _he_says_and_she_is_done(listener, _HE_ASKS)
    voice.pause = says


def _he_stops_her_saying_it(listener, voice):
    _she_is_saying_it(listener, voice)
    listener._process_transcript("stop", utterance_energy=0.02)
    voice.gate.set()
    assert _speak_and_wait(voice.engine, "")


@pytest.mark.parametrize("her_question_ends, runs", [
    pytest.param(_she_fails_to_say_it, 1, id="voice-fails"),
    pytest.param(_he_stops_her_saying_it, 0, id="stopped")])
def test_what_he_says_over_her_next_reply_is_not_said_over_her_question(
        listener, voice, archive, her_question_ends, runs):
    """She is not asking any more: the chime tells him his words were taken."""
    her_question_ends(listener, voice)
    voice.gate = threading.Event()
    listener.cfg.tune_enabled = True
    listener.enqueue_reply("Pense à rappeler le garage.")
    assert _wait_for(voice.engine.is_speaking)

    with patch("jarvis.output.tune_player.TunePlayer", _SilentTune), \
         patch("jarvis.output.tune_player.play_heard_chime") as chime:
        _he_says(listener, "oui")
    voice.gate.set()

    assert chime.called
    assert _settled(listener)
    assert archive.runs == runs


# ── What he said before does not ───────────────────────────────────────


@_SHE_DOES_NOT_SAY_IT
def test_a_yes_said_before_she_asked_is_never_an_answer(
        listener, voice, archive, silence):
    """Its turn comes next all the same, and is set aside: her question waits
    for what he says to it."""
    silence(voice)
    archive.before_she_asks = lambda: _he_says(listener, "oui")
    _he_says_and_she_is_done(listener, _HE_ASKS)

    assert archive.turns == [_HE_ASKS]
    assert archive.runs == 0

    _he_says_and_she_is_done(listener, "oui")
    assert archive.runs == 1


@_SHE_DOES_NOT_SAY_IT
def test_a_yes_begun_before_she_asked_is_never_an_answer(
        listener, voice, archive, silence):
    """The voice detector closes an utterance on the silence that follows it:
    one he had said by the time her question was shown ends after it."""
    silence(voice)
    began = []
    archive.before_she_asks = lambda: began.append(time.time())
    _he_says_and_she_is_done(listener, _HE_ASKS)

    for start in (began[0], 0):
        _he_says(listener, "oui", began=start)
        assert _settled(listener)

        assert archive.turns == [_HE_ASKS]
        assert archive.runs == 0
        assert _still_waiting(listener)

    _he_says_and_she_is_done(listener, "oui")
    assert archive.runs == 1


@_SHE_DOES_NOT_SAY_IT
def test_a_yes_added_to_what_he_had_begun_to_say_is_never_an_answer(
        listener, voice, archive, silence):
    """One turn holds both, and he began it before he had her question."""
    silence(voice)
    archive.before_she_asks = lambda: _she_takes(listener, "non laisse tomber")
    _he_says_and_she_is_done(listener, _HE_ASKS)
    assert listener.state_manager.is_collecting()

    _he_says_and_she_is_done(listener, "oui")

    assert archive.turns == [_HE_ASKS]
    assert archive.runs == 0
    assert _still_waiting(listener)

    _he_says_and_she_is_done(listener, "oui")
    assert archive.runs == 1


@_SHE_DOES_NOT_SAY_IT
def test_a_yes_answers_her_though_he_had_called_her_before_she_asked(
        listener, voice, archive, silence):
    """Her name alone says nothing. He begins with his yes, once he has her
    question."""
    silence(voice)
    archive.before_she_asks = lambda: _she_takes(listener, "")
    _he_says_and_she_is_done(listener, _HE_ASKS)

    time.sleep(0.05)
    now = time.time()
    listener._process_transcript("oui", utterance_energy=0.02,
                                 utterance_start_time=now, utterance_end_time=now)
    listener._hand_over(listener.state_manager.clear_collection())
    assert _settled(listener)

    assert archive.runs == 1


# ── While her voice is still at it ─────────────────────────────────────


def _she_is_saying_it(listener, voice):
    """Her question is shown, and her voice is at it until its gate opens."""
    voice.gate = threading.Event()
    _he_says_and_his_turn_ends(listener, _HE_ASKS)
    assert voice.entered.wait(WAIT), "she never began to say it"


def _she_is_about_to_say_it(listener, voice):
    """Her question is shown, and queued behind something her voice ends once
    its gate opens. Until then the engine does not say that it speaks."""
    voice.gate = threading.Event()
    voice.engine.speak("", completion_callback=lambda: voice.gate.wait(WAIT))
    _he_says_and_his_turn_ends(listener, _HE_ASKS)
    assert not voice.engine.is_speaking()


@pytest.mark.parametrize("when", [_she_is_about_to_say_it, _she_is_saying_it])
def test_a_yes_over_her_voice_waits_to_know_whether_she_says_it(
        listener, voice, archive, when):
    _fails(voice)
    when(listener, voice)
    _he_says(listener, "oui")
    time.sleep(0.2)
    assert archive.turns == [_HE_ASKS]
    assert _still_waiting(listener)

    voice.gate.set()
    assert _settled(listener)

    assert archive.runs == 1


@pytest.mark.parametrize("he_began_the_first", ["before", "after"])
def test_a_yes_he_says_twice_answers_her_once(
        listener, voice, archive, he_began_the_first):
    """Begun before her question was shown, the first is set aside: the
    second is his answer, not the same thing asked again."""
    _fails(voice)
    earlier = time.time()
    _she_is_saying_it(listener, voice)
    _he_says(listener, "oui", began=earlier if he_began_the_first == "before" else None)
    _he_says(listener, "oui")

    voice.gate.set()
    assert _settled(listener)

    assert archive.turns == [_HE_ASKS, "oui"]
    assert archive.runs == 1


@pytest.mark.parametrize("voice", ENGINES, indirect=True)
def test_a_yes_over_a_question_she_says_is_never_an_answer(
        listener, voice, archive):
    """He had not heard it. Her voice stops a moment before the listener knows
    that she said it: his turn waits for that too."""
    _she_is_saying_it(listener, voice)
    takes_note = listener.track_tts_finish

    def takes_its_time(**kwargs):
        time.sleep(0.3)
        takes_note(**kwargs)

    listener.track_tts_finish = takes_its_time
    _he_says(listener, "oui")
    time.sleep(0.05)  # more than the quiet she ends on, which is his to answer in

    voice.gate.set()
    assert _settled(listener)

    assert archive.runs == 0
    assert _still_waiting(listener)

    assert _wait_for_hot_window_active(listener, timeout=WAIT)
    _he_says_and_she_is_done(listener, "oui")
    assert archive.runs == 1


def test_a_yes_over_a_question_she_says_is_early_even_if_no_window_opens(
        listener, voice, archive, monkeypatch):
    """She said it: that nothing could open after it does not make it a
    question he was only shown."""
    def cannot_open(**_kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(listener, "activate_hot_window", cannot_open)
    _she_is_saying_it(listener, voice)
    _he_says(listener, "oui")
    time.sleep(0.05)  # more than the quiet she ends on, which is his to answer in

    voice.gate.set()
    assert _settled(listener)

    assert archive.runs == 0
    assert _still_waiting(listener)


def test_a_stop_while_her_voice_is_at_it_withdraws_her_question(
        listener, voice, archive):
    """He would not hear it: nothing he says next is an answer to it."""
    _she_is_saying_it(listener, voice)
    listener._process_transcript("stop", utterance_energy=0.02)

    voice.gate.set()
    _he_says_and_she_is_done(listener, "oui")

    assert archive.turns == [_HE_ASKS, "oui"]
    assert archive.runs == 0
    assert not _still_waiting(listener)


# ── Past its deadline ──────────────────────────────────────────────────


def _its_deadline_passes(listener):
    assert _wait_for(lambda: listener.dialogue_memory.peek_pending().has_expired())


@_SAID_OR_NOT
def test_past_its_deadline_her_question_takes_no_yes_and_holds_no_turn_back(
        listener, voice, archive, silence):
    listener.cfg.confirmation_ttl_sec = 0.3
    silence(voice)
    _he_says_and_she_is_done(listener, _HE_ASKS)
    _its_deadline_passes(listener)

    _he_says_and_she_is_done(listener, "oui", "quelle heure est-il")

    assert archive.turns == [_HE_ASKS, "oui", "quelle heure est-il"]
    assert archive.runs == 0


def test_a_question_he_stopped_is_withdrawn_past_its_deadline_too(
        listener, voice, archive):
    """Nothing is left that reads as waiting for him."""
    listener.cfg.confirmation_ttl_sec = 0.3
    _she_is_saying_it(listener, voice)
    listener._process_transcript("stop", utterance_energy=0.02)
    voice.gate.set()
    _its_deadline_passes(listener)

    _he_says_and_she_is_done(listener, "quelle heure est-il")

    assert archive.turns == [_HE_ASKS, "quelle heure est-il"]
    assert not _still_waiting(listener)


def test_what_he_asked_before_her_question_is_answered_once_its_deadline_has_passed(
        listener, voice, archive):
    """She is still saying it when his words reach her, and he said them
    before: Whisper is slower than her."""
    listener.cfg.confirmation_ttl_sec = 0.3
    earlier = time.time()
    _she_is_saying_it(listener, voice)
    _he_says(listener, "quelle heure est-il", began=earlier, ended=earlier)
    _its_deadline_passes(listener)

    voice.gate.set()
    assert _settled(listener)

    assert archive.turns == [_HE_ASKS, "quelle heure est-il"]
