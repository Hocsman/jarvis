"""What she says of a turn that has no answer.

The model returns nothing, or something nobody could read. What she says then
is written by code: fixed sentences in French, as every sentence this fork's
code speaks (`reply/reply.spec.md`, "Without an Answer"). The listener says
the first of them for a turn the engine fails outright
(`test_a_turn_without_a_reply.py`).

He can speak again without her name, so their wording is a contract with the
echo detector, as that of her confirmation question is
(`test_confirmation_voice_echo.py`): a transcript that scores as her own voice
is dropped before anything reads it.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import re
import sys
from unittest.mock import patch

import pytest
from rapidfuzz import fuzz

from jarvis.listening.echo_detection import EchoDetector
from jarvis.reply import engine

_EVALS = Path(__file__).resolve().parent.parent / "evals"
if str(_EVALS) not in sys.path:
    sys.path.insert(0, str(_EVALS))

from helpers import is_fallback_reply  # noqa: E402

_HALF_A_DATA_DUMP = '{"location": "Paris", "daily": [{"temperature_2m_max": 12.4, "wea'

# What he plausibly says next, as Whisper writes it. Not a lexicon the code
# matches on: it is the corpus the wording is measured against. It holds
# nothing that takes up her own words ("je reformule", "tu peux me répondre ?",
# "c'est quoi l'assistant de configuration ?"): in the window after any reply
# of hers that is taken for her voice coming back, and no wording avoids it.
# Nor does it hold what ends the exchange ("merci", "tant pis", "annule"):
# dropping that ends it too.
_HE_GOES_ON = [
    "Quel temps fera-t-il demain ?", "Quelle heure est-il ?", "Tu peux me dire l'heure ?",
    "Est-ce que tu peux me donner la météo ?", "Mets une alarme à sept heures.",
    "Je te repose ma question.", "Je te redemande la météo.", "Je répète.",
    "Répète.", "Réessaie.", "Essaie encore.", "Recommence.", "Encore une fois.",
    "Et maintenant ?", "Tu peux me répondre maintenant ?", "Tu m'entends ?",
    "Pourquoi ?", "Comment ça ?", "Qu'est-ce qui se passe ?", "C'est quoi le problème ?",
    "Je voulais dire demain.", "Je parlais de la météo.", "Quel modèle ?",
]


def _score(heard: str, spoken: str) -> float:
    """The comparison the listener makes in the window that follows."""
    return fuzz.partial_ratio(heard.lower(), spoken.lower())


def _as_whisper_may_write_it(words: str) -> list:
    """The same words, however Whisper ends them: a last mark that is also
    in her sentence is a letter more in common with it."""
    bare = words.rstrip(" ?.!")
    return [words, bare, bare + "."]


@pytest.fixture
def ask(mock_config, db, dialogue_memory):
    """One question to the real reply engine, whose model writes *content*,
    or sends nothing back when it is None."""
    def turn(content, model):
        mock_config.llm_chat_model = mock_config.ollama_chat_model = model
        response = content if content is None else {"message": {"role": "assistant", "content": content}}
        with ExitStack() as stack:
            for stand_in in (
                patch("jarvis.reply.engine.plan_query", return_value=[]),
                patch("jarvis.reply.engine.extract_search_params_for_memory", return_value={}),
                patch("jarvis.reply.engine.select_tools", return_value=[]),
                patch("jarvis.reply.engine.chat_with_messages", return_value=response),
            ):
                stack.enter_context(stand_in)
            return engine.run_reply_engine(
                db=db, cfg=mock_config, tts=None, text="quel temps fera-t-il demain",
                dialogue_memory=dialogue_memory)
    return turn


@pytest.mark.unit
@pytest.mark.parametrize("content, model, said", [
    pytest.param(None, "gpt-oss:20b", "NO_ANSWER_REPLY", id="nothing-came-back"),
    pytest.param("", "gpt-oss:20b", "NO_ANSWER_REPLY", id="an-empty-answer"),
    pytest.param(_HALF_A_DATA_DUMP, "gpt-oss:20b", "UNREADABLE_ANSWER_REPLY", id="unreadable"),
    pytest.param(_HALF_A_DATA_DUMP, "llama3.2:3b", "SMALL_MODEL_UNREADABLE_ANSWER_REPLY",
                 id="unreadable-from-a-small-model"),
])
def test_he_is_told_and_the_evals_know(ask, content, model, said):
    """A turn that gives up has its sentence, and no eval takes it for an
    answer."""
    reply = ask(content, model)

    assert reply == getattr(engine, said)
    assert is_fallback_reply(reply)


@pytest.mark.unit
def test_she_says_it_in_french_and_says_tu():
    """The language is a decision, not whatever an edit leaves behind. The
    words that show it are looked for in her sentences, never in his."""
    for sentence in engine.FALLBACK_REPLIES:
        words = set(re.findall(r"\w+", sentence.lower()))
        assert "je" in words and words & {"tu", "te"}, sentence


@pytest.mark.unit
@pytest.mark.parametrize("words", _HE_GOES_ON)
def test_what_he_says_next_is_not_taken_for_her_own_voice(words):
    """No margin is asked for, where the confirmation question asks for ten
    points: the closest of these comes within one of the limit. Dropped, it
    costs him to say it again with her name; an answer dropped costs him the
    action she asked about."""
    for sentence in engine.FALLBACK_REPLIES:
        for heard in _as_whisper_may_write_it(words):
            assert _score(heard, sentence) < EchoDetector.PURE_ECHO_THRESHOLD, (
                f"« {heard} » scores {_score(heard, sentence):.0f} against « {sentence} » "
                f"and would be dropped as her echo before anything read it")


@pytest.mark.unit
def test_a_wording_that_eats_his_words_would_fail_the_test_above():
    """A guard on the guard: her sentence would hold what he says."""
    eats_it = "Je n'ai pas pu te répondre. Tu peux me reposer ta question."

    assert "Je te repose ma question." in _HE_GOES_ON
    assert _score("Je te repose ma question.", eats_it) >= EchoDetector.PURE_ECHO_THRESHOLD
