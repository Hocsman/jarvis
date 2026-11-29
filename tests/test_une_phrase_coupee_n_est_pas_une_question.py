"""Half a sentence should wait for its other half.

Field trace (2026-08-16). The voice activity detector cut mid-sentence
and produced two utterances:

    "Ah d'accord le 23 août ça marche.  Quel est pour toi..."
    "baisser les prix de la rame"

The judge read the first as directed and returned "Quel est pour toi" —
four words, no object — and a whole reply turn ran on it. She answered by
asking what on earth he meant, which was the only honest thing to do with
half a question.

A minimum-length guard cannot fix this, and not merely imperfectly: it is
the wrong axis. The fragment is 17 characters and four words. Every
legitimate short query is shorter — "quelle heure" is 12, "et demain ?"
is 11, "tell me more" is 12 and the judge's own prompt names it as a
valid follow-up. A threshold catching the fragment kills all three.

The signal is not length, it is truncation, and Whisper writes it down:
the transcript ends in an ellipsis. Paired with a judge query that is
just the tail of that transcript — meaning the judge echoed the fragment
rather than resolving it into a question — that is a sentence still being
spoken.

Held, not dropped: the segment stays unprocessed so the next utterance's
judge call sees both halves and can compose the whole question.
"""

from __future__ import annotations

import pytest

from src.jarvis.listening.listener import _query_is_an_unfinished_fragment


COUPEE = "Ah d'accord le 23 août ça marche.  Quel est pour toi..."


def test_the_trailing_fragment_of_a_cut_sentence_is_held():
    assert _query_is_an_unfinished_fragment(COUPEE, "Quel est pour toi") is True


def test_a_unicode_ellipsis_counts_too():
    assert _query_is_an_unfinished_fragment("Quel est pour toi…",
                                            "Quel est pour toi") is True


def test_a_finished_sentence_is_never_held():
    """The control that matters most: this runs on every hot-window turn,
    and holding a real question costs him the turn."""
    assert _query_is_an_unfinished_fragment("Yuba, quelle heure est-il ?",
                                            "quelle heure est-il") is False


@pytest.mark.parametrize("court", ["quelle heure", "et demain ?",
                                   "tell me more", "stop"])
def test_the_short_queries_a_length_guard_would_have_killed_survive(court):
    assert _query_is_an_unfinished_fragment(court, court) is False


def test_a_judge_that_resolved_the_question_is_not_held():
    """An ellipsis alone is not enough. When the judge names the topic
    from earlier segments — which its prompt tells it to do — the query
    is no longer the tail of the transcript and the turn is real."""
    assert _query_is_an_unfinished_fragment(
        "et le prix, tu en penses quoi...",
        "que penses-tu du prix du Kestrel M3") is False


def test_case_and_spacing_do_not_defeat_the_comparison():
    assert _query_is_an_unfinished_fragment("Bon.  QUEL EST POUR TOI...",
                                            "quel est   pour toi") is True


def test_an_empty_query_is_not_a_fragment_decision():
    """Empty is another branch's problem; this guard must not claim it."""
    assert _query_is_an_unfinished_fragment(COUPEE, "") is False


# ---------------------------------------------------------------------------
# Through the listener: her name spelled as Whisper heard it
# ---------------------------------------------------------------------------

import json
import time
from unittest.mock import MagicMock, patch

from jarvis.config import get_default_config
from jarvis.listening.intent_judge import create_intent_judge
from test_hot_window_input import (
    _HIS_VOICE, _accepted_query, _console_lines, _create_listener, _level,
    _she_says, _wait_for_hot_window_active, _whisper_hears,
)


def _shown_as_current(prompt: str) -> str:
    """The utterance being judged as the judge's prompt shows it."""
    line = next(line for line in prompt.splitlines() if "CURRENT - JUDGE THIS" in line)
    return line.split('"', 1)[1].rsplit('"', 1)[0]


def _a_model_that_echoes_the_utterance():
    """A judge model that reads the utterance it is shown and hands it back
    as the query, its ellipsis left off: it echoes the fragment rather than
    resolve it."""

    def chat(model, messages, **_):
        query = _shown_as_current(messages[-1]["content"]).rstrip("…. ")
        return {"message": {"content": json.dumps({
            "directed": True, "query": query, "stop": False,
            "confidence": "high", "reasoning": "his follow-up"})}}

    backend = MagicMock()
    backend.chat.side_effect = chat
    return patch("jarvis.listening.intent_judge.get_auxiliary_backend",
                 return_value=backend)


def _in_the_hot_window_with_her_aliases():
    """A listener in the hot window after a reply of hers, its wake word
    configured with the default aliases, and the judge those settings
    build."""
    listener, _ = _create_listener(echo_tolerance=0.02, hot_window_seconds=3.0)
    listener.cfg.wake_aliases = list(get_default_config()["wake_aliases"])
    listener._intent_judge = create_intent_judge(listener.cfg)
    _she_says(listener, "Le train part à neuf heures.")
    assert _wait_for_hot_window_active(listener)
    return listener


def _he_says(listener, heard: str) -> None:
    """Whisper hears *heard* in his voice, begun once her reply had ended."""
    _whisper_hears(listener, heard, started=time.time(), level=_level(listener, _HIS_VOICE))


@pytest.mark.unit
class TestACutSentenceHoldingHerAlias:
    """Whisper writes her name as one of its aliases, and the judge is shown
    that alias as her name. Echoing the fragment, it hands back her name as
    it was shown it, and the fragment is still a piece of what he said."""

    @pytest.mark.parametrize("heard", [
        "Jervis, combien coûte un billet pour...",
        "Et toi jervis, combien coûte un billet pour…",
        "Jar is, combien coûte un billet pour...",
        "Jar  is, combien coûte un billet pour...",
        "Jervis_bot, combien coûte un billet pour...",
        "请问jervis现在几点…",
    ])
    @patch("builtins.print")
    def test_the_fragment_waits_for_the_rest(self, mock_print, heard):
        listener = _in_the_hot_window_with_her_aliases()
        with _a_model_that_echoes_the_utterance():
            _he_says(listener, heard)

        assert _accepted_query(listener) == ""
        assert any("Sentence still going" in line for line in _console_lines(mock_print))
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_a_finished_question_holding_her_alias_is_answered(self, mock_print):
        """The control: the same alias in a sentence Whisper did not cut."""
        listener = _in_the_hot_window_with_her_aliases()
        with _a_model_that_echoes_the_utterance():
            _he_says(listener, "Jervis, combien coûte un billet pour Lyon ?")

        assert "billet pour lyon" in _accepted_query(listener).lower()
        assert not any("Sentence still going" in line for line in _console_lines(mock_print))
        listener.state_manager.stop()
