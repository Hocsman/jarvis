"""A reply is spoken in one language, from its first sentence to its last.

The engine picks a voice per queued item, so the listener decides what each
item says about its language. Two things have to hold.

The language handed over is the one Whisper heard the user speak, because
that is the language she is assumed to answer in when `response_language`
is empty. The engine, which knows the configured language, decides which of
the two wins.

And one reply carries one language. A reply is spoken sentence by sentence
while the microphone is still open, so a transcript of something else can
land mid-reply and move the detected language. Sentence two in another
voice than sentence one is the failure: the reply would read as two
speakers.
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest

from src.jarvis.listening.echo_detection import EchoDetector
from src.jarvis.listening.room_floor import RoomFloor
from src.jarvis.output.streaming import SentenceStreamer


def _listener(detected="fr"):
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
    obj._reply_queue = None
    obj.dialogue_memory = None
    obj.tts.is_speaking.return_value = False
    obj.activate_hot_window = MagicMock()
    obj._last_detected_language = detected
    obj._speech_lock = threading.Lock()
    obj._tune_lock = threading.Lock()
    obj._stop_epoch = 0
    obj._should_stop = False
    obj._asked = None
    obj.db = None
    return obj


REPLY = ("Il fait beau à Bagneux aujourd'hui. "
         "La température atteint vingt-quatre degrés. "
         "Prends une veste quand même.")


def _languages(listener):
    return [c.kwargs.get("language") for c in listener.tts.speak.call_args_list]


def _tour(listener, reply, size=9, between=None, stream=True):
    """Hand over a query, as the listener does, and let the engine generate
    `reply` through the token callback before returning it."""
    from src.jarvis.listening.listener import _Turn

    turn = _Turn("question", listener._last_detected_language)

    def engine(*_args, on_token=None, **_kwargs):
        if stream and on_token is not None:
            for i in range(0, len(reply), size):
                on_token(reply[i:i + size])
                if between is not None:
                    between(i)
        return reply

    with patch("src.jarvis.reply.engine.run_reply_engine", side_effect=engine),             patch("src.jarvis.listening.listener.get_latency_journal"):
        listener._dispatch_query(turn)


@pytest.mark.unit
def test_a_reply_that_never_streamed_carries_the_language_it_was_heard_in():
    listener = _listener(detected="fr")

    _tour(listener, "Il fait beau.", stream=False)

    assert set(_languages(listener)) == {"fr"}


@pytest.mark.unit
@pytest.mark.parametrize("reply", [
    REPLY,
    "Il a répondu à son ami : « Avec plaisir ! »",
], ids=["three sentences", "a closing mark left alone"])
def test_every_part_of_a_streamed_reply_carries_the_same_language(reply):
    listener = _listener(detected="fr")

    _tour(listener, reply)

    langues = _languages(listener)
    assert len(langues) >= 3, "the reply should have been spoken in several pieces"
    assert set(langues) == {"fr"}


@pytest.mark.unit
def test_a_language_detected_mid_reply_does_not_change_the_voice_of_the_rest():
    listener = _listener(detected="fr")

    def _someone_else_speaks(_position):
        listener._last_detected_language = "en"

    _tour(listener, REPLY, between=_someone_else_speaks)

    assert set(_languages(listener)) == {"fr"}


@pytest.mark.unit
def test_the_next_reply_follows_the_language_heard_for_it():
    listener = _listener(detected="fr")
    _tour(listener, REPLY)
    listener.tts.speak.reset_mock()

    listener._last_detected_language = "de"
    _tour(listener, "Es ist heute schön in Berlin. Nimm eine Jacke mit.")

    assert set(_languages(listener)) == {"de"}


@pytest.mark.unit
def test_nothing_heard_means_no_language_is_claimed():
    """Whisper reports nothing before the first transcription. Inventing a
    language would pick a voice for it; saying nothing lets the engine fall
    back on what was configured."""
    listener = _listener(detected=None)

    _tour(listener, "Hello.", stream=False)

    assert set(_languages(listener)) == {None}


@pytest.mark.unit
def test_a_reply_queued_from_elsewhere_follows_the_last_language_heard():
    """A confirmation or a reminder has no utterance behind it, so the last
    language the user spoke is the best evidence of the one they read."""
    listener = _listener(detected="es")

    listener.enqueue_reply("Listo, ya está hecho.")
    listener.drain_reply_queue()

    assert set(_languages(listener)) == {"es"}
