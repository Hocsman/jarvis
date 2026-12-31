"""His question over her voice cuts her reply.

Field trace (2026-11-30): talking with her while others listened, he asked
over her replies of three sentences, and each question waited for the reply
in hand to be said whole: she answered every one of them 10 to 20 s after he
asked it, always the question before last, and seemed not to hear him.

A question he surely asked her, taken while her voice plays and her reply is
taken out of the microphone, silences that reply as a stop does, drops the
questions he asked before it that she has not begun to answer, and is answered
next. Surely asked: the judge says it was said to her and is sure, or her name
is in it, spelled as configured and not said in her reply. A question the
judge was unsure of waits its turn, as do words carrying only a close spelling
of her name, his words when her voice is left in the microphone, what he adds
to a question already being collected, and what he says while she still asks
the question she asked before acting.
"""

import threading
from unittest.mock import patch

import pytest

from jarvis.listening.listener import _AskedQuestion, _Turn
from jarvis.state import JarvisState, get_jarvis_state
from jarvis.tools.confirmation import describe_action

from test_a_turn_without_a_reply import _in_turn, published  # noqa: F401  (published is a fixture)
from test_elle_entend_pendant_qu_elle_reflechit import (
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


def _her_voice_ends_a_moment_after_it_is_cut(tts) -> None:
    """Interrupted, the engine aborts its stream at once and says it has
    stopped speaking once its playback loop notices, a moment later, as the
    real ones do (`tts.spec.md`, "Interrupting")."""
    def interrupt():
        threading.Timer(0.1, setattr, (tts.is_speaking, "return_value", False)).start()

    tts.interrupt.side_effect = interrupt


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
    def test_her_name_alone_stops_her_voice_and_she_waits_for_his_question(
            self, _print, canceller):
        """He called her: she stops and listens, and what he says next is
        his question."""
        listener, tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        _install_intent_judge(listener, None)

        _he_says_over_her(listener, "jarvis ?")

        assert tts.interrupt.called, "she went on talking over her name"
        assert listener.state_manager.is_collecting()
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_his_question_stops_a_reply_she_began_since_he_called_her(self, _print, canceller):
        """He had said her name alone, and she waits for his question. It
        begins with these words, not with her name."""
        listener, tts = _create_listener()
        listener._process_transcript("jarvis ?", utterance_energy=0.02)
        assert listener.state_manager.is_collecting()
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, _HER_NAME_AND_HIS_QUESTION)

        assert "demain" in _accepted_query(listener)
        assert tts.interrupt.called, "she went on talking over his question"
        listener.state_manager.stop()

    @pytest.mark.parametrize("verdict", [
        _make_judgment(directed=True, query="et pour demain à lyon", confidence="high"),
        _make_judgment(directed=True, query="et pour demain à lyon", confidence="medium"),
        _make_judgment(directed=True, query="", confidence="high"),
    ], ids=["sure-with-a-query", "unsure-her-name-decides", "sure-with-nothing-extracted"])
    @patch("builtins.print")
    def test_in_wake_word_mode_her_name_stops_her_voice(self, _print, canceller, verdict):
        """With the hot window off, the judge reads what he says over her
        voice in the wake word's mode, and takes it only with her name."""
        listener, tts = _create_listener()
        listener.cfg.hot_window_enabled = False
        _she_speaks_past_the_canceller(listener, canceller)
        _install_intent_judge(listener, verdict)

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

        assert any(line.lstrip().startswith("✋") for line in _console_lines(mock_print))
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_once_her_voice_is_cut_the_tune_says_his_question_was_taken(self, _print, canceller):
        """The chime is for a question taken while her voice goes on. Cut,
        her voice is gone at once though the engine says so a moment later:
        the thinking tune plays, and she listens on."""
        listener, tts = _create_listener()
        listener.cfg.tune_enabled = True
        _her_voice_ends_a_moment_after_it_is_cut(tts)
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        with patch("jarvis.output.tune_player.TunePlayer", _SilentTune), \
             patch("jarvis.output.tune_player.play_heard_chime") as chime:
            _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)

        assert listener._tune_player is not None and listener._tune_player.played
        chime.assert_not_called()
        assert get_jarvis_state().state == JarvisState.LISTENING
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_she_is_shown_speaking_until_she_is_shown_listening(
            self, _print, canceller, published):
        """Nothing is over in between: his question takes her reply's place."""
        listener, _tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)
        get_jarvis_state().set_state(JarvisState.SPEAKING)

        _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)

        assert _in_turn(published) == [JarvisState.SPEAKING, JarvisState.LISTENING]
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

    @pytest.mark.parametrize("verdict", [
        None,
        _make_judgment(directed=True, confidence="medium"),
        _make_judgment(directed=False, confidence="high", reasoning="said to someone else"),
    ], ids=["no-verdict", "an-unsure-verdict", "a-sure-rejection"])
    @patch("builtins.print")
    def test_a_word_only_close_to_her_name(self, _print, canceller, verdict):
        """"avis" passes for "jarvis" in the wake-word check, which takes
        what was said, but a guest or the television says it as often as
        he does: it is not sure enough to silence her."""
        listener, tts = _create_listener()
        _she_speaks_past_the_canceller(listener, canceller)
        judge = _install_intent_judge(listener, verdict)
        judge.last_failure_reason = "timed out"

        _he_says_over_her(listener, "à mon avis, il va pleuvoir demain")

        assert _accepted_query(listener)
        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_her_name_when_her_reply_says_it(self, _print, canceller):
        """Her reply names her, so the name heard over it may be her own
        voice coming back past the canceller."""
        listener, tts = _create_listener()
        _she_speaks_past_the_canceller(
            listener, canceller, "Ici Jarvis : demain, il fera beau à Marseille.")
        _install_intent_judge(listener, _make_judgment(directed=True, confidence="medium"))

        _he_says_over_her(listener, _HER_NAME_AND_HIS_QUESTION)

        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_what_he_adds_to_his_question_being_collected(self, _print, canceller):
        """Her name in it, an addition joins his question and leaves her
        reply alone."""
        listener, tts = _create_listener()
        listener.state_manager.start_collection("quel temps fera-t-il")
        _she_speaks_past_the_canceller(listener, canceller)
        _judge_that_reads_the_mode(listener)

        _he_says_over_her(listener, "jarvis, et aussi pour le week-end prochain")

        assert "week-end prochain" in _accepted_query(listener)
        assert not tts.interrupt.called
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_words_said_while_she_asks_her_question_before_acting(self, _print, canceller):
        """Cut, her question would never be heard."""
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

    @pytest.mark.parametrize("heard, cut", [
        (_HIS_QUESTION, False),
        ("jarvis, " + _HIS_QUESTION, True),
    ], ids=["without-her-name-it-chimes", "her-name-decides"])
    @patch("builtins.print")
    def test_an_unsure_question_in_the_hot_window_cuts_only_with_her_name(
            self, _print, canceller, heard, cut):
        """Her next reply began while the window her last one opened is
        still open, and the judge takes his question unsure: it waits its
        turn, and the chime says it was taken, unless her name is in it."""
        listener, tts = _create_listener(echo_tolerance=0.02, hot_window_seconds=3.0)
        listener.cfg.tune_enabled = True
        _she_says(listener, _HER_REPLY)
        assert _wait_for_hot_window_active(listener)
        _she_speaks_past_the_canceller(listener, canceller, "Et demain, il fera plus doux.")
        _install_intent_judge(listener, _make_judgment(
            directed=True, query=_HIS_QUESTION, confidence="medium"))

        with patch("jarvis.output.tune_player.TunePlayer", _SilentTune), \
             patch("jarvis.output.tune_player.play_heard_chime") as chime:
            listener._process_transcript(heard, utterance_energy=_level(listener, _HIS_VOICE))

        assert _accepted_query(listener)
        assert tts.interrupt.called == cut
        assert chime.called != cut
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
        _her_voice_ends_a_moment_after_it_is_cut(tts)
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

    @patch("builtins.print")
    def test_the_question_waiting_for_her_voice_to_end_is_dropped_too(
            self, mock_print, canceller):
        """Her reply was ready before she finished saying it, so the reply
        thread already holds his next question, waiting for her voice to
        end: it is dropped and named like the ones still queued."""
        engine = _Engine(reply="Il pleuvra sur Lyon.")
        engine.release.set()
        listener, tts, patcher = _listener_with(engine)
        _her_voice_ends_a_moment_after_it_is_cut(tts)
        try:
            _she_speaks_past_the_canceller(listener, canceller)
            listener._hand_over("et la météo ?")
            assert _wait_for(lambda: listener._turn_in_hand is not None)
            _judge_that_reads_the_mode(listener)

            _he_says_over_her(listener, _HIS_LONG_FOLLOW_UP)
            _his_silence_runs_out(listener)

            assert _wait_for(lambda: engine.queries == [_HIS_LONG_FOLLOW_UP.lower()])
            assert _settled(listener)
            assert any("et la météo" in line for line in _console_lines(mock_print)), \
                "the console does not say which question was dropped"
        finally:
            _stop(listener, patcher)
