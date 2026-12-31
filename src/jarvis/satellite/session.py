"""One device, connected: it listens, she answers, it plays.

The reader thread of the connection calls ``on_text``, ``on_audio`` and
``tick``. Each turn runs on a thread of its own, so a device that hangs up or
asks for silence is heard while she is still thinking. Everything the turn
needs from her (ears, answer, voice) is handed in, so a session is tested
with no model, no socket and no sound card.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from ..debug import debug_log
from ..output.streaming import SentenceStreamer, unsaid
from . import protocol
from .audio import OpusDecoder, OpusEncoder, Utterance
from .controls import Controls, Line
from .photos import ExpectPhoto

# Packets sent ahead of the clock. The device plays from a short queue: too
# few and a late packet is heard as a gap, too many and "stop" takes that long.
_LEAD_FRAMES = 5
_FRAME_SEC = protocol.FRAME_MS / 1000
# Nobody has spoken for this long after her last word: the connection closes
# and the device goes back to waiting for its wake word, its microphone shut.
IDLE_CLOSE_SEC = 30.0
# Longest a held button is recorded.
_LONGEST_HELD_SAMPLES = 16000 * 30


class NotReady(Exception):
    """She cannot answer yet. The message is shown on the device."""


@dataclass(frozen=True)
class Heard:
    text: str
    language: Optional[str] = None


class Turn:
    """One question he asked, and her answer until he has heard it."""

    def __init__(self, device: str) -> None:
        # Where he asked, by the name the device gives itself.
        self.device = device
        # What that device does when told to, None when it offers nothing.
        self.controls: Optional[Controls] = None
        # Set once nobody is waiting for the answer any more.
        self.off = threading.Event()
        # Whether he heard her answer to its end, every sentence of it.
        self.heard = False
        # Whether her answer is a question that his next words may settle.
        self.asks = False

    def wanted(self) -> bool:
        return not self.off.is_set()


@dataclass(frozen=True)
class Brain:
    """What a session needs from her.

    ``hear(samples)``: the words in 16 kHz mono samples; raises NotReady.
    ``answer(text, language, on_token, turn)``: her reply, or None.
        ``turn.wanted()`` turns false when nobody is waiting for it any more,
        and ``turn.heard`` true once he has heard it. It sets ``turn.asks``
        when the reply is a question that his next words may settle.
    ``render(text, language)``: her voice, as ``(samples, rate)`` chunks.
    """

    hear: Callable[[np.ndarray], Heard]
    answer: Callable[..., Optional[str]]
    render: Callable[[str, Optional[str]], Iterable[Tuple[np.ndarray, int]]]


class _Mouth:
    """Says sentences on the device, at the speed they are heard."""

    def __init__(self, session: "Session", turn: Turn, language: Optional[str]) -> None:
        self._session = session
        self._turn = turn
        self._language = language
        self._sentences: "queue.Queue[Optional[str]]" = queue.Queue()
        self._encoder = OpusEncoder()
        self._started_at: Optional[float] = None
        self._sent = 0
        self._lost_a_sentence = False
        # What her voice last broke on, if it did.
        self.broke_on: Optional[Exception] = None
        self._thread = threading.Thread(target=self._run, name="satellite-voice", daemon=True)
        self._thread.start()

    def say(self, sentence: str) -> None:
        if sentence.strip():
            self._sentences.put(sentence)

    def finish(self) -> bool:
        """Return once everything has been heard, or the turn was stopped.

        Whether she said anything at all.
        """
        self._sentences.put(None)
        self._thread.join()
        return self._started_at is not None

    def _run(self) -> None:
        try:
            while self._turn.wanted():
                try:
                    # Bounded, so "stop" silences the device now rather than
                    # when she has finished writing the reply nobody wants.
                    sentence = self._sentences.get(timeout=0.1)
                except queue.Empty:
                    continue
                if sentence is None:
                    self._send_packets(self._encoder.finish())
                    break
                try:
                    if not self._say_one(sentence):
                        self._lost_a_sentence = True
                except Exception as e:
                    # One sentence lost, not the rest of the reply.
                    self._lost_a_sentence = True
                    self.broke_on = e
                    debug_log(f"satellite: sentence not spoken: {e!r}", "satellite")
            self._wait_until_heard()
            # Settled before the device is told she has finished: what he says
            # from then on may be the answer to what he has just heard.
            self._turn.heard = (self._started_at is not None and self._turn.wanted()
                                and not self._lost_a_sentence)
        finally:
            if self._started_at is not None:
                self._session.send(protocol.speech(self._session.id, "stop"))
                self._session.speaking.release()

    def _say_one(self, sentence: str) -> bool:
        """Whether any sound came of it: without one it was not heard."""
        announced = False
        for samples, rate in self._session.brain.render(sentence, self._language):
            if not announced:
                # Announced with its sound rather than before it: until then
                # the device is still showing that she is thinking.
                self._open()
            if not self._turn.wanted():
                break
            if not announced:
                self._session.send(protocol.speech(self._session.id, "sentence_start", sentence))
                announced = True
            self._send_packets(self._encoder.feed(samples, rate))
        return announced

    def _open(self) -> None:
        if self._started_at is not None:
            return
        # A voice he has cut short closes first: its "stop", coming after this
        # "start", would silence this one.
        self._session.speaking.acquire()
        if not self._turn.wanted():
            self._session.speaking.release()
            return
        self._started_at = time.monotonic()
        self._session.send(protocol.face(self._session.id, "neutral"))
        self._session.send(protocol.speech(self._session.id, "start"))

    def _send_packets(self, packets: Iterable[bytes]) -> None:
        for packet in packets:
            now = time.monotonic()
            if now - self._started_at > self._sent * _FRAME_SEC:
                # The device has run dry (she was writing the next sentence).
                # Its clock restarts here, or the packets it missed would be
                # sent all at once.
                self._started_at = now - self._sent * _FRAME_SEC
            due = self._started_at + (self._sent - _LEAD_FRAMES) * _FRAME_SEC
            if due > now and self._turn.off.wait(due - now):
                return
            if not self._turn.wanted():
                return
            self._session.send_audio(packet, timestamp_ms=self._sent * protocol.FRAME_MS)
            self._sent += 1

    def _wait_until_heard(self) -> None:
        if self._started_at is not None:
            left = self._started_at + self._sent * _FRAME_SEC - time.monotonic()
            if left > 0:
                self._turn.off.wait(left)


class Session:
    """The conversation with one connected device.

    ``headers`` are the ones it connected with: they name it, and may say
    which framing it speaks. ``expect_photo`` opens the door to a photo of
    its, None when it can be given no address to post one to.
    """

    def __init__(self, link: Any, brain: Brain, utterance: Utterance, *,
                 headers: Mapping[str, str], expect_photo: Optional[ExpectPhoto],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.id = uuid.uuid4().hex
        self.brain = brain
        # Held by the voice open on the device: there is one at a time.
        self.speaking = threading.Lock()
        self._link = link
        self._utterance = utterance
        self._header_version = headers.get("Protocol-Version")
        # A device that gives no name is known for this connection only.
        self.device = headers.get("Device-Id") or self.id
        self._clock = clock
        self._decoder = OpusDecoder()
        self._hello: Optional[protocol.Hello] = None
        self._line = Line(self.id, self.send)
        self._expect_photo = expect_photo
        self._lock = threading.Lock()
        self._turn: Optional[Turn] = None
        # Set to stop what the device does for her outside a turn, while it does.
        self._errand_off: Optional[threading.Event] = None
        self._listening = False
        # Samples recorded while a button is held; None in the hands-free
        # modes, where the end of speech is hers to find.
        self._held: Optional[List[np.ndarray]] = None
        self._quiet_since = clock()

    # ── What the connection calls ─────────────────────────────────────

    def on_text(self, text: str) -> None:
        message = protocol.parse_message(text)
        if message is None:
            debug_log("satellite: unreadable message ignored", "satellite")
            return
        kind = message["type"]
        if kind == "hello":
            self._hello = protocol.parse_hello(message, self._header_version)
            debug_log(f"satellite: connected, {self._hello}", "satellite")
            self.send(protocol.hello_reply(self.id))
        elif kind == "listen":
            self._on_listen(message)
        elif kind == "abort":
            debug_log("satellite: asked to stop talking", "satellite")
            self._he_stops_her()
            # A device woken while she thinks goes on wearing the face it was
            # given, and now it is listening.
            self.send(protocol.face(self.id, "neutral"))
        elif kind == "mcp":
            self._line.on_answer(message)
        # Anything else is not used.

    def on_audio(self, data: bytes) -> None:
        with self._lock:
            if self._hello is None or not self._listening or self._turn is not None:
                # Before its hello, or while she thinks or speaks: what the
                # microphone picks up then is the room, or her own voice.
                return
        opus = protocol.unpack_audio(data, self._hello.version)
        if opus is None:
            return
        try:
            samples = self._decoder.decode(opus)
        except Exception as e:
            debug_log(f"satellite: packet not decoded: {e!r}", "satellite")
            return
        if self._held is not None:
            if sum(map(len, self._held)) < _LONGEST_HELD_SAMPLES:
                self._held.append(samples)
            return
        said = self._utterance.feed(samples)
        if said is not None:
            self._begin_turn(said)

    def tick(self) -> None:
        """Called between messages: hang up when the conversation is over."""
        with self._lock:
            busy = self._turn is not None or self._errand_off is not None
        if busy or self._utterance.speaking or self._held is not None:
            self._quiet_since = self._clock()
        elif self._clock() - self._quiet_since >= IDLE_CLOSE_SEC:
            debug_log("satellite: nobody is talking, closing", "satellite")
            self._link.close()

    def close(self) -> None:
        """The device is gone: nothing more is said to it."""
        self._stop_turn()
        self._line.close()

    # ── Sending ───────────────────────────────────────────────────────

    def send(self, message: Any) -> None:
        """Send, and take a dead connection for the end of the turn."""
        try:
            self._link.send(message)
        except Exception as e:
            debug_log(f"satellite: not sent, the device is gone: {e!r}", "satellite")
            self._stop_turn()

    def send_audio(self, opus: bytes, *, timestamp_ms: int) -> None:
        self.send(protocol.pack_audio(opus, self._hello.version, timestamp_ms))

    # ── Listening ─────────────────────────────────────────────────────

    def _on_listen(self, message: Dict[str, Any]) -> None:
        state = message.get("state")
        if state == "start":
            held = message.get("mode") == "manual"
            if held:
                # Pressing the button while she thinks is all a device held to
                # talk says to ask something else.
                self._he_stops_her()
            # Starting afresh also drops the wake word, which some firmwares
            # send before this and which is not part of the question.
            self._utterance.reset()
            self._held = [] if held else None
            self._quiet_since = self._clock()
            self._listening = True
        elif state == "stop":
            self._listening = False
            held, self._held = self._held, None
            said = np.concatenate(held) if held else self._utterance.take()
            if said is not None and len(said):
                self._begin_turn(said)
        # "detect" names the wake word; "start" follows it.

    # ── A turn ────────────────────────────────────────────────────────

    def _stop_turn(self) -> None:
        """Nobody is waiting for her answer any more.

        The turn is let go of at once. She may be writing the reply for a good
        while yet, and what he says meanwhile is his next question.
        """
        with self._lock:
            turn, self._turn = self._turn, None
            if turn is not None:
                turn.off.set()

    def _he_stops_her(self) -> None:
        """He has touched the device, or called her: the turn ends, and so does
        what he had sent the device to do from the computer."""
        self._stop_turn()
        with self._lock:
            if self._errand_off is not None:
                self._errand_off.set()

    @contextlib.contextmanager
    def errand(self) -> Iterator[Optional[Controls]]:
        """What the device does when told to, for something he approved at the
        computer. It is not hung up on meanwhile."""
        off = threading.Event()
        with self._lock:
            self._errand_off = off
        try:
            yield self._controls(off)
        finally:
            with self._lock:
                self._errand_off = None

    def _controls(self, off: threading.Event) -> Optional[Controls]:
        if self._hello is None or not self._hello.has_tools:
            return None
        return Controls(self._line, off, self._expect_photo)

    def _begin_turn(self, said: np.ndarray) -> None:
        turn = Turn(self.device)
        turn.controls = self._controls(turn.off)
        with self._lock:
            if self._turn is not None:
                return
            self._turn = turn
        threading.Thread(target=self._run_turn, args=(turn, said),
                         name="satellite-turn", daemon=True).start()

    def _run_turn(self, turn: Turn, said: np.ndarray) -> None:
        try:
            self._answer(turn, said)
        except NotReady as e:
            self._tell(turn, protocol.alert(self.id, "Patiente un instant", str(e), "sleepy"))
        except Exception as e:
            debug_log(f"satellite: turn failed: {e!r}", "satellite")
            print(f"  ⚠️ Satellite: no reply given: {e}", flush=True)
            self._tell(turn, protocol.alert(self.id, "Erreur", "Je n'ai pas pu répondre."))
        finally:
            with self._lock:
                # Otherwise he has moved on, and what he is saying now is not
                # to be thrown away.
                if self._turn is turn:
                    self._utterance.reset()
                    self._quiet_since = self._clock()
                    self._turn = None

    def _tell(self, turn: Turn, message: str) -> None:
        """Send what only someone still waiting for the answer should see."""
        if turn.wanted():
            self.send(message)

    def _answer(self, turn: Turn, said: np.ndarray) -> None:
        heard = self.brain.hear(said)
        if not turn.wanted() or not heard.text:
            return
        self.send(protocol.heard(self.id, heard.text))
        self.send(protocol.face(self.id, "thinking"))

        mouth = _Mouth(self, turn, heard.language)
        sentences = SentenceStreamer()
        spoken: List[str] = []

        def on_token(delta: str) -> None:
            if not turn.wanted():
                return
            for sentence in sentences.feed(delta):
                mouth.say(sentence)
                spoken.append(sentence)

        try:
            reply = self.brain.answer(heard.text, heard.language, on_token, turn) or ""
            # The reply is the truth and the tokens are its preview: what the
            # preview did not cover is said now. A question he is to approve is
            # said whole whatever was said before it: his yes is worth what he
            # heard.
            mouth.say(reply if turn.asks
                      else unsaid(reply, " ".join(spoken), sentences.flush()))
        finally:
            said_something = mouth.finish()
        if said_something:
            return
        if mouth.broke_on is None:
            # Nothing to say, so no "stop" either to put the thinking face away.
            self._tell(turn, protocol.face(self.id, "neutral"))
            return
        print(f"  ⚠️ Satellite: her reply could not be spoken: {mouth.broke_on}", flush=True)
        # Told apart from no reply: she may have done what he asked, and he is
        # not to ask for it twice.
        self._tell(turn, protocol.alert(
            self.id, "Sans voix",
            "J'ai répondu, mais ma voix ne marche pas. Regarde l'ordinateur."))
