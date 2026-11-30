"""His question over her voice cuts her reply.

Field trace (2026-11-30): talking with her while others listened, he asked
over her replies of three sentences, and each question waited for the reply
in hand to be said whole: she answered every one of them 10 to 20 s after he
asked it, always the question before last, and seemed not to hear him.

A question he surely asked her, taken while her voice plays and her reply is
taken out of the microphone, silences that reply as a stop does, drops the
questions waiting behind it, and is answered next. Surely asked: her name is
in it, or the judge says it was said to her and is sure. A question the judge
was unsure of waits its turn, as do his words when her voice is left in the
microphone, what he adds to a question already being collected, and what he
says while she still asks the question she asked before acting.
"""

import time
from unittest.mock import patch

import pytest

from jarvis.listening.listener import _AskedQuestion, _Turn
from jarvis.state import JarvisState, get_jarvis_state
from jarvis.tools.confirmation import describe_action

from test_elle_entend_pendant_qu_elle_reflechit import (
    WAIT,
    _Engine,
    _listener_with,
    _settled,
    _spoken,
    _stop,
    _wait_for,
)
from test_hot_window_input import (  # noqa: F401  (canceller is a fixture)
    _ASKED_ID,
    _HER_REPLY,
    _HER_WEATHER_REPLY,
    _HIS_LONG_FOLLOW_UP,
    _HIS_QUESTION,
    _HIS_VOICE,
    _SilentTune,
    _accepted_query,
    _console_lines,
    _create_listener,
    _he_says_over_her,
    _her_question_waits,
    _his_silence_runs_out,
    _install_intent_judge,
    _judge_that_reads_the_mode,
    _level,
    _make_judgment,
    _she_says,
    _she_speaks_past_the_canceller,
    _wait_for_hot_window_active,
    canceller,
)

_HER_NAME_AND_HIS_QUESTION = "jarvis, et pour demain à lyon ?"


def _her_voice_stops_when_interrupted(tts) -> None:
    """The engine stops playing when it is interrupted, as the real one does."""
    tts.interrupt.side_effect = lambda: setattr(tts.is_speaking, "return_value", False)


@pytest.mark.unit
class TestASureQuestionCutsHerReply:

    @patch("builtins.print")
    def test_his_follow_up_the_judge_is_sure_of_stops_her_voice(self, _print, canceller):
        listener, tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)

        assert _accepted_query(listener) == _HIS_LONG_FOLLOW_UP.lower()
        assert tts.interrupt.called, "she went on talking over his question"
        listener.state_manager.stop()

    @pytest.mark.parametrize("verdict", [
        None,
        _make_judgment(directed=True, confidence="medium"),
    ], ids=["no-verdict", "an-unsure-verdict"])
    @patch("builtins.print")
    def test_her_name_stops_her_voice_whatever_the_judge_says(self, _print, canceller, verdict):
        listener, tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        judge = _install_intent_judge(listener, verdict)
        judge.last_failure_reason = "timed out"

        _he_says_over_her(listener, _HER_NAME_AND_HIS_QUESTION)

        assert "demain" in _accepted_query(listener)
        assert tts.interrupt.called, "she went on talking over her name"
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_the_console_says_her_reply_was_cut(self, mock_print, canceller):
        listener, _tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)

        assert any(line.lstrip().startswith("✂️") for line in _console_lines(mock_print))
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_once_her_voice_stops_the_tune_says_his_question_was_taken(self, _print, canceller):
        """The chime is for a question taken while her voice goes on; once
        it has stopped, the thinking tune plays, and she listens on."""
        listener, tts = _create_listener()
        listener.cfg.tune_enabled = True
        _her_voice_stops_when_interrupted(tts)
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        with patch("jarvis.output.tune_player.TunePlayer", _SilentTune), \
             patch("jarvis.output.tune_player.play_heard_chime") as chime:
            _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)

        assert listener._tune_player is not None and listener._tune_player.played
        chime.assert_not_called()
        assert get_jarvis_state().state == JarvisState.LISTENING
        listener.state_manager.stop()


@pytest.mark.unit
class TestWhatDoesNotCutHerReply:

    @patch("builtins.print")
    def test_her_name_with_her_voice_left_in_the_microphone(self, _print):
        """Without the canceller, what is heard while she speaks can be her
        own voice saying her name: his question waits its turn."""
        listener, tts = _create_listener(tts_speaking=True)
        listener.echo_detector.track_tts_start(_HER_WEATHER_REPLY, baseline_energy=0.005)

        _he_says_over_her(listener, "jarvis, quel temps fera-t-il demain à marseille ?")

        assert "marseille" in _accepted_query(listener)
        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_what_he_adds_to_his_question_being_collected(self, _print, canceller):
        listener, tts = _create_listener()
        listener.state_manager.start_collection("quel temps fera-t-il")
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, "et aussi pour le week-end prochain")

        assert "week-end prochain" in _accepted_query(listener)
        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_words_said_while_she_asks_her_question_before_acting(self, _print, canceller):
        """They come before her question and are set aside when their turn
        comes: cut, her question would never be heard."""
        listener, tts = _create_listener()
        _her_question_waits(listener)
        listener._asked = _AskedQuestion(_ASKED_ID, _Turn("archive mes photos"))
        _she_speaks_past_the_canceller(
            listener, canceller, describe_action("archivePhotos", {}, "action").spoken)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, "oui, vas-y, lance tout")

        assert _accepted_query(listener)
        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_a_question_the_judge_was_unsure_of(self, _print, canceller):
        """Her next reply began while the window her last one opened is
        still open: an unsure rejection is overridden there and his words
        are kept, but nobody was sure they were for her."""
        listener, tts = _create_listener(echo_tolerance=0.02, hot_window_seconds=3.0)
        _she_says(listener, _HER_REPLY)
        assert _wait_for_hot_window_active(listener)
        _she_speaks_past_the_canceller(listener, canceller, "Et demain, il fera plus doux.")
        _install_intent_judge(listener, _make_judgment(
            directed=False, confidence="medium", reasoning="background conversation"))

        listener._process_transcript(_HIS_QUESTION, utterance_energy=_level(listener, _HIS_VOICE))

        assert _accepted_query(listener) == _HIS_QUESTION
        assert not tts.interrupt.called
        listener.state_manager.stop()


class _HerTimeThenHisAnswer(_Engine):
    """Her reply to his first question streams its first sentence and is
    held there until released; every later question has a reply of its own,
    at once."""

    ANSWER = "Demain, il pleuvra sur Lyon."

    def __init__(self):
        super().__init__(before=["Il est midi pile, Monsieur."],
                         after=["Et il fera beau cet après-midi."],
                         reply="Il est midi pile, Monsieur. Et il fera beau cet après-midi.")

    def __call__(self, db, cfg, tts, query, dm, **kwargs):
        if self.queries:
            self.queries.append(query)
            return self.ANSWER
        return super().__call__(db, cfg, tts, query, dm, **kwargs)


@pytest.mark.unit
class TestHisQuestionIsAnsweredNext:

    @staticmethod
    def _she_is_saying_her_first_sentence(engine, canceller):
        listener, tts, patcher = _listener_with(engine)
        _her_voice_stops_when_interrupted(tts)
        listener._hand_over("quelle heure est-il")
        assert _wait_for(lambda: _spoken(tts) == [engine.before[0]])
        _she_speaks_past_the_canceller(listener, canceller, engine.before[0])
        _judge_that_reads_the_mode(listener)
        return listener, tts, patcher

    @patch("builtins.print")
    def test_the_rest_of_her_reply_is_not_said_and_his_question_is_answered(
            self, _print, canceller):
        engine = _HerTimeThenHisAnswer()
        listener, tts, patcher = self._she_is_saying_her_first_sentence(engine, canceller)
        try:
            _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)
            _his_silence_runs_out(listener)
            engine.release.set()

            assert _wait_for(lambda: engine.queries == ["quelle heure est-il",
                                                        _HIS_LONG_FOLLOW_UP.lower()])
            assert _settled(listener)
            assert _spoken(tts) == ["Il est midi pile, Monsieur.", engine.ANSWER]
        finally:
            engine.release.set()
            _stop(listener, patcher)

    @patch("builtins.print")
    def test_the_questions_waiting_behind_her_reply_are_dropped(self, mock_print, canceller):
        engine = _HerTimeThenHisAnswer()
        listener, tts, patcher = self._she_is_saying_her_first_sentence(engine, canceller)
        try:
            listener._hand_over("et la météo ?")

            _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)
            _his_silence_runs_out(listener)
            engine.release.set()

            assert _wait_for(lambda: len(engine.queries) == 2)
            assert _settled(listener)
            assert engine.queries == ["quelle heure est-il", _HIS_LONG_FOLLOW_UP.lower()]
            assert any("et la météo" in line for line in _console_lines(mock_print)), \
                "the console does not say which question was dropped"
        finally:
            engine.release.set()
            _stop(listener, patcher)
