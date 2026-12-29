"""One device, connected: it listens, she answers, it plays.

The reader thread of the connection calls ``on_text``, ``on_audio`` and
``tick``. Each turn runs on a thread of its own, so a device that hangs up or
asks for silence is heard while she is still thinking. Everything the turn
needs from her (ears, answer, voice) is handed in, so a session is tested
with no model, no socket and no sound card.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..debug import debug_log
from ..output.streaming import SentenceStreamer
from . import protocol
from .audio import OpusDecoder, OpusEncoder, Utterance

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


@dataclass(frozen=True)
class Brain:
    """What a session needs from her.

    ``hear(samples)``: the words in 16 kHz mono samples; raises NotReady.
    ``answer(text, language, on_token, wanted)``: her reply, or None.
        ``wanted()`` turns false when nobody is waiting for it any more.
    ``render(text, language)``: her voice, as ``(samples, rate)`` chunks.
    """

    hear: Callable[[np.ndarray], Heard]
    answer: Callable[..., Optional[str]]
    render: Callable[[str, Optional[str]], Iterable[Tuple[np.ndarray, int]]]


class _Turn:
    def __init__(self) -> None:
        self.off = threading.Event()


class _Mouth:
    """Says sentences on the device, at the speed they are heard."""

    def __init__(self, session: "Session", turn: _Turn, language: Optional[str]) -> None:
        self._session = session
        self._turn = turn
        self._language = language
        self._sentences: "queue.Queue[Optional[str]]" = queue.Queue()
        self._encoder = OpusEncoder()
        self._started_at: Optional[float] = None
        self._sent = 0
        self._thread = threading.Thread(target=self._run, name="satellite-voice", daemon=True)
        self._thread.start()

    def say(self, sentence: str) -> None:
        if sentence.strip():
            self._sentences.put(sentence)

    def finish(self) -> None:
        """Return once everything has been heard, or the turn was stopped."""
        self._sentences.put(None)
        self._thread.join()

    def _run(self) -> None:
        try:
            while not self._turn.off.is_set():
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
                    self._say_one(sentence)
                except Exception as e:
                    # One sentence lost, not the rest of the reply.
                    debug_log(f"satellite: sentence not spoken: {e!r}", "satellite")
            self._wait_until_heard()
        finally:
            if self._started_at is not None:
                self._session.send(protocol.speech(self._session.id, "stop"))

    def _say_one(self, sentence: str) -> None:
        announced = False
        for samples, rate in self._session.brain.render(sentence, self._language):
            if self._turn.off.is_set():
                return
            if not announced:
                # Announced with its sound rather than before it: until then
                # the device is still showing that she is thinking.
                self._open()
                self._session.send(protocol.speech(self._session.id, "sentence_start", sentence))
                announced = True
            self._send_packets(self._encoder.feed(samples, rate))

    def _open(self) -> None:
        if self._started_at is None:
            self._session.send(protocol.face(self._session.id, "neutral"))
            self._session.send(protocol.speech(self._session.id, "start"))
            self._started_at = time.monotonic()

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
            if self._turn.off.is_set():
                return
            self._session.send_audio(packet, timestamp_ms=self._sent * protocol.FRAME_MS)
            self._sent += 1

    def _wait_until_heard(self) -> None:
        if self._started_at is not None:
            left = self._started_at + self._sent * _FRAME_SEC - time.monotonic()
            if left > 0:
                self._turn.off.wait(left)


class Session:
    """The conversation with one connected device."""

    def __init__(self, link: Any, brain: Brain, utterance: Utterance, *,
                 header_version: Optional[str] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.id = uuid.uuid4().hex
        self.brain = brain
        self._link = link
        self._utterance = utterance
        self._header_version = header_version
        self._clock = clock
        self._decoder = OpusDecoder()
        self._hello: Optional[protocol.Hello] = None
        self._lock = threading.Lock()
        self._turn: Optional[_Turn] = None
        self._worker: Optional[threading.Thread] = None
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
            self._stop_turn()
        # Anything else (the device's own tools, ``mcp``) is not used.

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
            busy = self._turn is not None
        if busy or self._utterance.speaking or self._held is not None:
            self._quiet_since = self._clock()
        elif self._clock() - self._quiet_since >= IDLE_CLOSE_SEC:
            debug_log("satellite: nobody is talking, closing", "satellite")
            self._link.close()

    def close(self) -> None:
        """The device is gone: nothing more is said to it."""
        self._stop_turn()

    def wait(self, timeout: Optional[float] = None) -> None:
        """Wait for the turn in hand, for the shutdown and the tests."""
        worker = self._worker
        if worker is not None:
            worker.join(timeout)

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
            # Starting afresh also drops the wake word, which some firmwares
            # send before this and which is not part of the question.
            self._utterance.reset()
            self._held = [] if message.get("mode") == "manual" else None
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
        with self._lock:
            turn = self._turn
        if turn is not None:
            turn.off.set()

    def _begin_turn(self, said: np.ndarray) -> None:
        turn = _Turn()
        with self._lock:
            if self._turn is not None:
                return
            self._turn = turn
        self._worker = threading.Thread(
            target=self._run_turn, args=(turn, said), name="satellite-turn", daemon=True)
        self._worker.start()

    def _run_turn(self, turn: _Turn, said: np.ndarray) -> None:
        try:
            self._answer(turn, said)
        except NotReady as e:
            self.send(protocol.alert(self.id, "Patiente un instant", str(e), "sleepy"))
        except Exception as e:
            debug_log(f"satellite: turn failed: {e!r}", "satellite")
            print(f"  ⚠️ Satellite: no reply given: {e}", flush=True)
            self.send(protocol.alert(self.id, "Erreur", "Je n'ai pas pu répondre."))
        finally:
            self._utterance.reset()
            self._quiet_since = self._clock()
            with self._lock:
                self._turn = None

    def _answer(self, turn: _Turn, said: np.ndarray) -> None:
        heard = self.brain.hear(said)
        if turn.off.is_set() or not heard.text:
            return
        self.send(protocol.heard(self.id, heard.text))
        self.send(protocol.face(self.id, "thinking"))

        mouth = _Mouth(self, turn, heard.language)
        sentences = SentenceStreamer()
        streamed = 0

        def on_token(delta: str) -> None:
            nonlocal streamed
            if turn.off.is_set():
                return
            for sentence in sentences.feed(delta):
                mouth.say(sentence)
                streamed += len(sentence) + 1

        try:
            reply = self.brain.answer(
                heard.text, heard.language, on_token, lambda: not turn.off.is_set())
            # The reply is the truth and the tokens are its preview: what the
            # preview did not cover is said now.
            mouth.say((reply or "")[streamed:])
        finally:
            mouth.finish()
        if not turn.off.is_set() and not reply:
            self.send(protocol.face(self.id, "neutral"))
