"""The whole reply is said, once, and the window opens at the end.

The pieces are tested apart: the streamer cuts, the echo reference
accumulates, the queue carries its callbacks. This is the assembly, and
the two things it must not get wrong are the two that would be heard.

Nothing may be said twice, and nothing may be dropped. `_speak_reply`
finishes what streaming started, so it must find exactly what is left to
say, whatever else was said before the reply and however its sentences
are spaced.

And the hot window opens once, after everything. Opening it per sentence
would let her own next sentence in as a follow-up — the failure three
guards were written for on 2026-08-16, which streaming would otherwise
walk straight back into.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from src.jarvis.listening.echo_detection import EchoDetector
from src.jarvis.listening.room_floor import RoomFloor
from src.jarvis.output.streaming import SentenceStreamer


def _listener():
    from src.jarvis.listening.listener import VoiceListener

    obj = VoiceListener.__new__(VoiceListener)
    obj.tts = MagicMock()
    obj.tts.enabled = True
    obj.echo_detector = EchoDetector()
    obj.cfg = MagicMock()
    obj._tune_player = None
    obj.state_manager = MagicMock()
    obj._room_floor = RoomFloor(frame_ms=20)
    obj._streamed_sentences = []
    obj._sentence_streamer = SentenceStreamer()
    obj._last_detected_language = None
    obj._reply_queue = None
    obj.dialogue_memory = None
    obj.tts.is_speaking.return_value = False
    obj.tts.quiet_tail.return_value = 0.0
    obj.activate_hot_window = MagicMock()
    obj._speech_lock = threading.Lock()
    obj._tune_lock = threading.Lock()
    obj._stop_epoch = 0
    obj._should_stop = False
    obj._dictation_active = False
    obj._asked = None
    obj.db = None
    return obj


def _tour_en_cours():
    from src.jarvis.listening.listener import _Turn

    return _Turn("question")


REPONSE = ("Il fait beau à Bagneux aujourd'hui. "
           "La température atteint vingt-quatre degrés. "
           "Prends une veste quand même.")


def _tour(listener, reponse: str, ecrit: Optional[str] = None, taille: int = 9,
          asks: Optional[str] = None):
    """Generate through the token callback, then finish on `reponse`.
    `ecrit` is all the model wrote, when that is not the reply alone."""
    ecrit = reponse if ecrit is None else ecrit
    sur_jeton = listener._speak_as_it_comes(_tour_en_cours())
    for i in range(0, len(ecrit), taille):
        sur_jeton(ecrit[i:i + taille])
    listener._speak_reply(reponse, asks=asks)


def _dit(listener):
    return [c.args[0] for c in listener.tts.speak.call_args_list]


def _entendu(listener):
    """What she said that makes a sound: the end-of-reply marker is blank."""
    return [m for m in _dit(listener) if m.strip()]


def _elle_parle(listener, muette=lambda texte: False) -> list[int]:
    """Her engine reports each text said to its end, in turn, and nothing of
    one `muette` makes it say without a sound; the end-of-reply marker it
    always reports (`tts.spec.md`). How many windows were open after each."""
    fenetres = []
    for appel in listener.tts.speak.call_args_list:
        if not (appel.args[0] and muette(appel.args[0])):
            appel.kwargs["completion_callback"]()
        fenetres.append(listener.activate_hot_window.call_count)
    return fenetres


def _sans_mot(texte: str) -> bool:
    return not any(map(str.isalnum, texte))


def test_the_first_sentence_leaves_before_the_last_is_written():
    """The point of the whole exercise."""
    listener = _listener()
    sur_jeton = listener._speak_as_it_comes(_tour_en_cours())

    sur_jeton("Il fait beau à Bagneux aujourd'hui. La tempér")

    assert _dit(listener) == ["Il fait beau à Bagneux aujourd'hui."]


def test_everything_is_said_exactly_once():
    """Nothing spoken twice, nothing dropped: the assembled speech is the
    reply, word for word."""
    listener = _listener()

    _tour(listener, REPONSE)

    assert " ".join(_entendu(listener)).split() == REPONSE.split()


def test_the_window_opens_once_and_at_the_end():
    """Per sentence, she would take her own next sentence for a
    follow-up."""
    listener = _listener()

    _tour(listener, REPONSE)

    *avant, a_la_fin = _elle_parle(listener)
    assert avant == [0] * len(avant)
    assert a_la_fin == 1


def test_the_echo_reference_holds_the_whole_reply():
    """Streaming must not undo the guard that stopped her answering
    herself: an echo of the first sentence has to still match."""
    from src.jarvis.listening.listener import _carries_speech_she_did_not_say

    listener = _listener()

    _tour(listener, REPONSE)

    assert _carries_speech_she_did_not_say(
        "il fait beau à bagneux aujourd'hui",
        listener.echo_detector._last_tts_text) is False


@pytest.mark.parametrize("parle", [
    pytest.param(lambda listener, reponse: listener._speak_reply(reponse), id="said whole"),
    pytest.param(lambda listener, reponse: _tour(listener, reponse), id="streamed"),
])
def test_the_next_reply_has_an_echo_reference_of_its_own(parle):
    """Compared with two replies at once, what he says to the second could
    match the first and be taken for her."""
    listener = _listener()
    suivante = "C'est noté pour demain. Bonne soirée."

    _tour(listener, REPONSE)
    parle(listener, suivante)

    assert listener.echo_detector.her_reply_as_said == suivante


def test_a_reply_that_never_streamed_is_spoken_whole():
    """The fallback, and the path every non-voice caller still takes. A
    backend that does not stream must lose nothing but latency."""
    listener = _listener()

    listener._speak_reply(REPONSE)

    assert _entendu(listener) == [REPONSE]


def test_a_reply_of_one_unterminated_fragment_is_still_said():
    listener = _listener()

    _tour(listener, "bien sûr")

    assert " ".join(_dit(listener)).strip() == "bien sûr"


def test_without_tts_there_is_no_token_callback():
    """No mouth, no streaming — and the engine is handed nothing rather
    than a callback that would raise on every token."""
    listener = _listener()
    listener.tts.enabled = False

    assert listener._speak_as_it_comes(_tour_en_cours()) is None


# ── What is left once the reply is known ───────────────────────────────
#
# What she says while the model writes is a preview of the reply, and not
# always its beginning: a sentence written before a tool call is said, and
# is no part of it. Nor does it tell how the sentences are spaced. What is
# left is found by the words she said.

# The reply the engine returns, all the model wrote when that is something
# else, and what she says.
_FINS = pytest.mark.parametrize("reponse, ecrit, dit", [
    pytest.param(
        "Il fera douze degrés à Paris. Prends un manteau.",
        "Je vérifie la météo de demain.\n\nIl fera douze degrés à Paris. Prends un manteau.",
        ["Je vérifie la météo de demain.", "Il fera douze degrés à Paris.", "Prends un manteau."],
        id="a sentence before a tool call"),
    pytest.param(
        "Paris.",
        "Je vérifie si c'est Lyon ou Paris.\n\nParis.",
        ["Je vérifie si c'est Lyon ou Paris.", "Paris."],
        id="an announcement that ends in the words of the answer"),
    pytest.param(
        "12.5 degrés demain.",
        "Je convertis : 12.\n12.5 degrés demain.",
        ["Je convertis : 12.", "12.5 degrés demain."],
        id="an announcement that ends on the first digits of the answer"),
    # Two calls to the model, and nothing between their texts.
    pytest.param(
        '"Salut" veut dire bonjour. Voilà tout.',
        'Je regarde."Salut" veut dire bonjour. Voilà tout.',
        ['Je regarde."Salut" veut dire bonjour.', "Voilà tout."],
        id="an answer that runs into the announcement"),
    # The engine hands back the text of the object, not the object.
    pytest.param(
        "Il fera douze degrés. Prends un manteau.",
        '{"response": "Il fera douze degrés. Prends un manteau."}',
        ['{"response": "Il fera douze degrés.', "Prends un manteau."],
        id="a reply written as JSON"),
    # The tool she announced asks first, and the code writes the question.
    pytest.param(
        "Je m'apprête à envoyer un message. Tu valides ?",
        "D'accord, je m'en occupe.\n\n",
        ["D'accord, je m'en occupe.", "Je m'apprête à envoyer un message. Tu valides ?"],
        id="nothing in common"),
    pytest.param(
        "Le premier point.\n\nLe deuxième point.\n\nLe troisième point.\n\nVoilà tout.",
        None,
        ["Le premier point.", "Le deuxième point.", "Le troisième point.", "Voilà tout."],
        id="paragraphs"),
    # No space follows a full-width stop.
    pytest.param(
        "今日は雨です。傘は必要です。気をつけてね",
        None,
        ["今日は雨です。", "傘は必要です。", "気をつけてね"],
        id="full-width stops"),
    pytest.param(
        "Le premier point.\n\nLe deuxième point.\n\nLe troisième point.\n\nEt c'est bien tout.",
        "Le premier point.\n\nLe deuxième point.\n\nLe troisième point.\n\nEt c'est bien tout.\n",
        ["Le premier point.", "Le deuxième point.", "Le troisième point.", "Et c'est bien tout."],
        id="all of it said already"),
    pytest.param(
        "Il a répondu : « Avec plaisir ! »",
        None,
        ["Il a répondu : « Avec plaisir !", "»"],
        id="a closing mark alone"),
])


@_FINS
def test_nothing_of_her_reply_is_lost_or_said_twice(reponse, ecrit, dit):
    listener = _listener()

    _tour(listener, reponse, ecrit)

    assert _entendu(listener) == dit


@_FINS
def test_the_window_opens_once_however_the_reply_ends(reponse, ecrit, dit):
    """Something left to say, all of the reply or nothing: it opens after
    everything."""
    listener = _listener()

    _tour(listener, reponse, ecrit)

    *avant, a_la_fin = _elle_parle(listener)
    assert avant == [0] * len(avant)
    assert a_la_fin == 1


@pytest.mark.parametrize("reponse, ecrit", [
    pytest.param(REPONSE, REPONSE + "\n", id="a line end after the last sentence"),
    pytest.param("今日は雨です。傘は必要です。", None, id="a full-width stop"),
    pytest.param("Il a répondu : « Avec plaisir ! »", None, id="a closing mark alone"),
])
def test_the_window_opens_on_a_reply_that_ends_without_words(reponse, ecrit):
    """Her voice may make no sound of a closing mark, and reports nothing of
    it then: he has heard the reply all the same."""
    listener = _listener()

    _tour(listener, reponse, ecrit)
    _elle_parle(listener, muette=_sans_mot)

    listener.activate_hot_window.assert_called_once()


@pytest.mark.parametrize("muette, fenetres", [
    pytest.param(lambda texte: False, 1, id="she says it"),
    pytest.param(_sans_mot, 0, id="she makes no sound of it"),
])
def test_the_window_opens_on_a_reply_without_a_word_if_he_heard_it(muette, fenetres):
    listener = _listener()

    listener._speak_reply("👍")
    _elle_parle(listener, muette=muette)

    assert listener.activate_hot_window.call_count == fenetres


@pytest.mark.parametrize("ecrit", [
    pytest.param("https://x.io/?Jem'apprêteàlancerscreenshot.Tuvalides? ",
                 id="the same letters in a link"),
    pytest.param("Je m'apprête à lancer screenshot. ", id="the same words"),
])
def test_the_question_he_is_to_approve_is_said_whole(ecrit):
    """His yes lets an action run, so he must have heard the question. What
    the model wrote before it proves nothing: her voice says "a page under
    x.io" for a link, whatever its letters spell."""
    question = "Je m'apprête à lancer screenshot. Tu valides ?"
    listener = _listener()

    _tour(listener, question, ecrit, asks="a request")

    assert _entendu(listener) == [ecrit.strip(), question]


@_FINS
def test_whatever_she_said_is_in_the_echo_reference(reponse, ecrit, dit):
    """A sentence written before a tool call comes back through the
    microphone like any other."""
    listener = _listener()

    _tour(listener, reponse, ecrit)

    assert listener.echo_detector.her_reply_as_said == " ".join(dit)


def test_the_answer_is_whole_after_a_tool_the_model_announced():
    """Through the reply engine: it hands her what the model writes on every
    call of a turn, the one that asks for a tool included, and returns the
    answer alone."""
    from src.jarvis.memory.conversation import DialogueMemory
    from src.jarvis.tools.types import ToolExecutionResult
    from tests.test_distinct_calls_of_one_tool import _answer, _call, _engine_patches
    from tests.test_engine_tool_carryover_guard import _mock_cfg

    demande = _call("getWeather", {"location": "Paris"}, "c1")
    demande["message"]["content"] = "Je vérifie la météo de demain.\n\n"
    appels = iter([demande, _answer("Il fera douze degrés à Paris. Prends un manteau.")])

    def modele(*, on_token, **_kwargs):
        reponse = next(appels)
        on_token(reponse["message"]["content"])
        return reponse

    listener = _listener()
    listener.cfg = _mock_cfg()
    listener.dialogue_memory = DialogueMemory()
    with ExitStack() as pile:
        for remplace in _engine_patches(select=["getWeather"]) + [
            patch("src.jarvis.reply.engine.plan_query", return_value=[]),
            patch("src.jarvis.reply.engine.chat_with_messages", side_effect=modele),
            patch("src.jarvis.reply.engine.run_tool", return_value=ToolExecutionResult(
                success=True, reply_text="Paris: 12°C.")),
            patch("src.jarvis.listening.listener.get_latency_journal"),
        ]:
            pile.enter_context(remplace)
        listener._dispatch_query(_tour_en_cours())

    assert _entendu(listener) == [
        "Je vérifie la météo de demain.", "Il fera douze degrés à Paris.", "Prends un manteau."]


def test_a_sentence_the_engine_would_not_take_is_not_lost():
    """`speak` raising mid-reply costs a repetition, never words."""
    listener = _listener()
    refusee = "La température atteint vingt-quatre degrés."

    def speak(texte, **_kwargs):
        if texte == refusee:
            raise RuntimeError("no voice")

    listener.tts.speak.side_effect = speak

    _tour(listener, REPONSE + " Bonne journée.")

    assert refusee in _entendu(listener)[-1]
