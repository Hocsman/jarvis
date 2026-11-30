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

import json
import time
from unittest.mock import MagicMock, patch

import pytest

from jarvis.listening.intent_judge import create_intent_judge
from jarvis.listening.listener import _query_is_an_unfinished_fragment
from test_hot_window_input import (
    _HIS_VOICE, _accepted_query, _console_lines, _create_listener, _current_line,
    _is_beeping, _level, _quoted, _she_says, _transcript_lines,
    _wait_for_hot_window_active, _whisper_hears,
)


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

_HER_ALIASES = ["jervis", "jar is"]


def _a_model_that_reads_what_he_said(query=None):
    """A judge model that hands back, as the query, what it is shown he
    said, his lines one after the other, the ellipsis closing them left off:
    it echoes a fragment, and makes one question of two halves. Given a
    *query*, it hands that back instead. Returns the patch that puts it
    behind the judge, and the prompts it is shown."""
    prompts = []

    def chat(model, messages, **_):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        his = [_quoted(line) for line in _transcript_lines(prompt) if "during TTS" not in line]
        said = " ".join(his).rstrip("…. ") if query is None else query
        return {"message": {"content": json.dumps({
            "directed": True, "query": said, "stop": False,
            "confidence": "high", "reasoning": "his follow-up"})}}

    backend = MagicMock()
    backend.chat.side_effect = chat
    return patch("jarvis.listening.intent_judge.get_auxiliary_backend",
                 return_value=backend), prompts


def _in_the_hot_window_with_her_aliases():
    """A listener in the hot window after a reply of hers, its wake word
    configured with `_HER_ALIASES`, and the judge those settings build."""
    listener, _ = _create_listener(echo_tolerance=0.02, hot_window_seconds=3.0)
    listener.cfg.wake_aliases = list(_HER_ALIASES)
    listener._intent_judge = create_intent_judge(listener.cfg)
    _she_says(listener, "Le train part à neuf heures.")
    assert _wait_for_hot_window_active(listener)
    return listener


def _he_says(listener, heard: str) -> None:
    """Whisper hears *heard* in his voice, begun once her reply had ended."""
    _whisper_hears(listener, heard, started=time.time(), level=_level(listener, _HIS_VOICE))


def _held(mock_print) -> bool:
    return any("Sentence still going" in line for line in _console_lines(mock_print))


@pytest.mark.unit
class TestACutSentenceHoldingHerAlias:
    """Whisper writes her name as one of its aliases. The judge's query
    spells her name as the judge was shown it, and the fragment is still a
    piece of what he said, read the same way."""

    @pytest.mark.parametrize("heard", [
        "Jervis, combien coûte un billet pour...",
        "Et toi jervis, combien coûte un billet pour…",
        "Jar is, combien coûte un billet pour...",
    ])
    @patch("builtins.print")
    def test_the_fragment_shown_with_her_name_waits_for_the_rest(self, mock_print, heard):
        listener = _in_the_hot_window_with_her_aliases()
        judge_model, prompts = _a_model_that_reads_what_he_said()
        with judge_model:
            _he_says(listener, heard)

        assert listener._intent_judge.config.assistant_name in _quoted(_current_line(prompts[-1]))
        assert _accepted_query(listener) == ""
        assert _held(mock_print)
        listener.state_manager.stop()

    @pytest.mark.parametrize("heard", [
        "Jar  is, combien coûte un billet pour...",
        "Jervis_bot, combien coûte un billet pour...",
        "请问jervis现在几点…",
    ])
    @patch("builtins.print")
    def test_the_fragment_waits_however_the_judge_spells_her(self, mock_print, heard):
        """Forms of her alias the judge may be shown as heard or as her
        name: whichever it is shown, it waits."""
        listener = _in_the_hot_window_with_her_aliases()
        judge_model, _ = _a_model_that_reads_what_he_said()
        with judge_model:
            _he_says(listener, heard)

        assert _accepted_query(listener) == ""
        assert _held(mock_print)
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_her_name_alone_before_the_cut_waits_for_the_rest(self, mock_print):
        """The model hands back the alias, which the judge writes as her
        name: a piece of what he said, as it would be with her name heard as
        configured."""
        listener = _in_the_hot_window_with_her_aliases()
        judge_model, _ = _a_model_that_reads_what_he_said(query=_HER_ALIASES[0])
        with judge_model:
            _he_says(listener, f"Euh, {_HER_ALIASES[0]}...")

        assert _accepted_query(listener) == ""
        assert _held(mock_print)
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_the_next_utterance_completes_it(self, mock_print):
        """Held, the half is left for the judge to read beside the next
        utterance, and the beep it started stops."""
        listener = _in_the_hot_window_with_her_aliases()
        listener.cfg.tune_enabled = True
        judge_model, prompts = _a_model_that_reads_what_he_said()
        with judge_model:
            _he_says(listener, "Jervis, combien coûte un billet pour...")
            assert _held(mock_print)
            assert not _is_beeping(listener)
            _he_says(listener, "Lyon, en seconde classe.")

        assert len(_transcript_lines(prompts[-1])) == 2
        accepted = _accepted_query(listener).lower()
        assert "billet pour" in accepted and "seconde classe" in accepted
        listener.state_manager.stop()

    @patch("builtins.print")
    def test_a_finished_question_holding_her_alias_is_answered(self, mock_print):
        """The control: the same alias in a sentence Whisper did not cut."""
        listener = _in_the_hot_window_with_her_aliases()
        judge_model, _ = _a_model_that_reads_what_he_said()
        with judge_model:
            _he_says(listener, "Jervis, combien coûte un billet pour Lyon ?")

        assert "billet pour lyon" in _accepted_query(listener).lower()
        assert not _held(mock_print)
        listener.state_manager.stop()
