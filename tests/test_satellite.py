"""📡 A small device on the network talks to her and she talks back.

The device here is a real client: it reads its configuration over HTTP,
connects over a WebSocket with the key it was given, and exchanges real Opus.
Only what needs a model is stood in for: hearing, answering and the voice.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus
from websockets.sync.client import connect

from jarvis.satellite import SATELLITE_ORIGIN, controls as controls_module, protocol
from jarvis.satellite import server as server_module
from jarvis.satellite import session as session_module
from jarvis.satellite.audio import HEARING_RATE, OpusDecoder, OpusEncoder, Utterance
from jarvis.satellite.server import SatelliteServer, _is_nearby, read_or_create_key
from jarvis.satellite.session import Brain, Heard, NotReady, Session, Turn

pytestmark = pytest.mark.unit

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows alone lets the two meet")

KEY = "a-key-for-the-tests"
FRAME = HEARING_RATE * protocol.FRAME_MS // 1000


def _tone(seconds: float, rate: int, hertz: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * hertz * t) * 9000).astype(np.int16)


def _pitch(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(float)))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[int(spectrum.argmax())])


class _Loud:
    """A detector for tones, which no detector of voices takes for one."""

    samples = 320

    def reset(self):
        pass

    def __call__(self, frame):
        return bool(np.abs(frame).mean() > 500)


def _utterance(**overrides) -> Utterance:
    return Utterance(_Loud(), **{
        "silence_ms": 200, "pre_roll_ms": 100, "longest_ms": 5000, **overrides})


class Her:
    """Stands in for her ears, her answer and her voice."""

    def __init__(self, reply="Il est midi.", tokens=None, language="fr"):
        self.reply, self.tokens, self.language = reply, tokens or [], language
        self.recordings: list = []
        self.asked: list = []
        self.turns: list = []
        self.rendered: list = []
        self.words = "Quelle heure est-il ?"
        self.release = threading.Event()
        self.release.set()

    def hear(self, samples):
        self.recordings.append(samples)
        return Heard(self.words, self.language)

    def answer(self, text, language, on_token, turn):
        self.asked.append((text, language))
        self.turns.append(turn)
        for token in self.tokens:
            on_token(token)
        self.release.wait(5)
        return self.reply if turn.wanted() else None

    def render(self, text, language=None):
        self.rendered.append((text, language))
        yield _tone(0.2, 22050), 22050

    @property
    def brain(self) -> Brain:
        # Looked up at each call, so a test can change her mid-conversation.
        return Brain(hear=lambda *said: self.hear(*said),
                     answer=lambda *asked: self.answer(*asked),
                     render=lambda *sentence: self.render(*sentence))


@pytest.fixture
def house():
    """Her server, open on ports the system picked."""
    opened = []

    def open_house(her, **utterance):
        server = SatelliteServer(
            host="127.0.0.1", voice_port=0, config_port=0, key=KEY,
            new_session=lambda link, headers: Session(
                link, her.brain, _utterance(**utterance), headers=headers),
        )
        server.start()
        opened.append(server)
        return server

    yield open_house
    for server in opened:
        server.stop()


HIS_NETWORK = "the-name-of-his-wifi"


class Speaker:
    """The part of a device's firmware that sets its own volume, as
    xiaozhi-esp32 2.2.4 does it (``main/mcp_server.cc``)."""

    def __init__(self, volume=50, loudest=100):
        self.volume, self.loudest = volume, loudest
        # Every level it was told to take. The firmware writes each to flash.
        self.told: list = []

    def answers(self, call) -> list:
        """What the device sends back for one ``mcp`` payload."""
        assert call["jsonrpc"] == "2.0" and call["method"] == "tools/call"
        assert type(call["id"]) is int
        tool, given = call["params"]["name"], call["params"]["arguments"]
        if tool == "self.get_device_status":
            return [self.returns(call["id"], json.dumps({
                "audio_speaker": {"volume": self.volume}, "screen": {"brightness": 75},
                "network": {"type": "wifi", "ssid": HIS_NETWORK}}))]
        if tool == "self.audio_speaker.set_volume":
            if type(given.get("volume")) is not int:
                return [self.refuses(call["id"], "Missing valid argument: volume")]
            if not 0 <= given["volume"] <= 100:
                return [self.refuses(call["id"], "Value is out of range")]
            self.told.append(given["volume"])
            self.volume = min(given["volume"], self.loudest)
            return [self.returns(call["id"], "true")]
        return [self.refuses(call["id"], f"Unknown tool: {tool}")]

    @staticmethod
    def returns(number, text) -> dict:
        return {"jsonrpc": "2.0", "id": number, "result": {
            "content": [{"type": "text", "text": text}], "isError": False}}

    @staticmethod
    def refuses(number, why) -> dict:
        return {"jsonrpc": "2.0", "id": number, "error": {"message": why}}


class Device:
    """A xiaozhi device, as small as it can be. With a ``speaker`` it offers
    its own tools, as the firmware does; without one it is an older board."""

    def __init__(self, server, *, version=1, mode="auto", name="a robot", speaker=None):
        self.version, self.mode, self.speaker = version, mode, speaker
        with urllib.request.urlopen(_config_request(server), timeout=5) as answer:
            given = json.load(answer)["websocket"]
        self.link = connect(given["url"], compression=None, additional_headers={
            "Authorization": f"Bearer {given['token']}", "Protocol-Version": str(version),
            **({"Device-Id": name} if name else {})}).__enter__()
        self.messages: list = []
        self.audio: list = []
        self.say({"type": "hello", "version": version, "transport": "websocket",
                  **({"features": {"mcp": True}} if speaker else {}),
                  "audio_params": {"format": "opus", "sample_rate": 16000,
                                   "channels": 1, "frame_duration": 60}})
        self.hello = json.loads(self.link.recv(timeout=5))

    def say(self, message):
        self.link.send(json.dumps(message))

    def listen(self):
        self.say({"type": "listen", "state": "start", "mode": self.mode})

    def speak(self, samples):
        encoder = OpusEncoder()
        for packet in [*encoder.feed(samples, HEARING_RATE), *encoder.finish()]:
            self.link.send(protocol.pack_audio(packet, self.version))

    def ask(self, seconds=0.6):
        self.listen()
        self.speak(np.concatenate([
            _tone(seconds, HEARING_RATE), np.zeros(HEARING_RATE // 2, dtype=np.int16)]))

    def hear_until(self, done, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            got = self.link.recv(timeout=max(0.01, deadline - time.monotonic()))
            if isinstance(got, bytes):
                self.audio.append((time.monotonic(), got))
                continue
            message = json.loads(got)
            if message["type"] == "mcp" and self.speaker:
                for answer in self.speaker.answers(message["payload"]):
                    self.say({"type": "mcp", "payload": answer})
                continue
            self.messages.append(message)
            if done(message):
                return message
        raise AssertionError(f"never came; got {self.messages}")

    def hear_reply(self):
        return self.hear_until(lambda m: m["type"] == "tts" and m["state"] == "stop")

    def played(self) -> np.ndarray:
        decoder = OpusDecoder()
        return np.concatenate([
            decoder.decode(protocol.unpack_audio(packet, self.version))
            for _, packet in self.audio])


def _voiced_seconds(recording: np.ndarray) -> float:
    return len(recording[np.abs(recording) > 500]) / HEARING_RATE


def _config_request(server, key=KEY, body=None, host=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.config_port}/xiaozhi/ota/{key}/",
        data=None if body is None else json.dumps(body).encode())
    if host:
        request.add_header("Host", host)
    return request


# ── A conversation ───────────────────────────────────────────────────────


class TestAConversation:
    @pytest.mark.parametrize("version", [1, 2, 3])
    def test_he_asks_and_hears_the_answer(self, house, version):
        her = Her(reply="Il est midi.")
        device = Device(house(her), version=version)

        device.ask()
        device.hear_reply()

        kinds = [(m["type"], m.get("state")) for m in device.messages]
        assert kinds == [("stt", None), ("llm", None), ("llm", None),
                         ("tts", "start"), ("tts", "sentence_start"), ("tts", "stop")]
        assert device.messages[0]["text"] == her.words
        assert device.messages[4]["text"] == "Il est midi."
        assert her.asked == [(her.words, "fr")]
        # Her voice comes out at the right speed and pitch.
        assert _pitch(device.played(), HEARING_RATE) == pytest.approx(440, abs=15)

    def test_what_he_says_reaches_her_whole(self, house):
        her = Her()
        device = Device(house(her))

        device.ask(seconds=1.0)
        device.hear_reply()

        (recording,) = her.recordings
        assert _voiced_seconds(recording) == pytest.approx(1.0, abs=0.1)
        assert _pitch(recording, HEARING_RATE) == pytest.approx(440, abs=15)

    def test_the_first_sentence_leaves_before_the_reply_is_written(self, house):
        her = Her(tokens=["Voici la première phrase. ", "Et la seconde"],
                  reply="Voici la première phrase. Et la seconde.")
        her.release.clear()
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m.get("state") == "sentence_start")
        assert [text for text, _ in her.rendered] == ["Voici la première phrase."]

        her.release.set()
        device.hear_reply()
        # Nothing said twice, nothing left out.
        assert [text for text, _ in her.rendered] == ["Voici la première phrase.", "Et la seconde."]

    @pytest.mark.parametrize("tokens, reply, spoken", [
        # She announced what she was about to do, then asked first.
        (["D'accord, je m'en occupe. Un instant."],
         "Je m'apprête à envoyer un message. Tu valides ?",
         ["D'accord, je m'en occupe.", "Je m'apprête à envoyer un message. Tu valides ?"]),
        # She announced what she was looking up, then answered.
        (["Je vérifie la météo de demain. ", "Il fera douze degrés à Paris. ", "Prends un"],
         "Il fera douze degrés à Paris. Prends un manteau.",
         ["Je vérifie la météo de demain.", "Il fera douze degrés à Paris.", "Prends un manteau."]),
        (["Le premier point.\n\nLe deuxième point.\n\nLe troisième point.\n\nVoilà"],
         "Le premier point.\n\nLe deuxième point.\n\nLe troisième point.\n\nVoilà tout.",
         ["Le premier point.", "Le deuxième point.", "Le troisième point.", "Voilà tout."]),
        (["傘は必要です。", "今日は雨です。明日"], "傘は必要です。今日は雨です。明日は晴れます。",
         ["傘は必要です。", "今日は雨です。", "明日は晴れます。"]),
        # Her answer is in the words her announcement ended on.
        (["Je vérifie si c'est Lyon ou Paris. ", "Paris."], "Paris.",
         ["Je vérifie si c'est Lyon ou Paris.", "Paris."]),
        # Nothing came between her announcement and her answer.
        (['Je regarde."Salut" veut dire bonjour. ', "Voilà tout."],
         '"Salut" veut dire bonjour. Voilà tout.',
         ['Je regarde."Salut" veut dire bonjour.', "Voilà tout."]),
    ], ids=["asked first", "looked it up", "paragraphs", "no spaces", "the same words",
            "run together"])
    def test_nothing_of_her_reply_is_lost_or_said_twice(self, house, tokens, reply, spoken):
        her = Her(tokens=tokens, reply=reply)
        device = Device(house(her))

        device.ask()
        device.hear_reply()

        assert [text for text, _ in her.rendered] == spoken

    def test_a_second_question_follows_the_first(self, house):
        her = Her()
        device = Device(house(her))

        device.ask()
        device.hear_reply()
        device.ask()
        device.hear_reply()

        assert len(her.asked) == 2

    def test_the_button_says_when_he_has_finished(self, house):
        """Held to talk: a pause does not cut him, letting go does."""
        her = Her()
        device = Device(house(her), mode="manual")
        pause = np.zeros(HEARING_RATE, dtype=np.int16)

        device.listen()
        device.speak(np.concatenate([_tone(0.5, HEARING_RATE), pause, _tone(0.5, HEARING_RATE)]))
        time.sleep(0.3)
        assert her.recordings == []
        device.say({"type": "listen", "state": "stop"})
        device.hear_reply()

        assert len(her.recordings) == 1
        assert len(her.recordings[0]) / HEARING_RATE == pytest.approx(2.0, abs=0.15)

    def test_the_wake_word_sent_first_is_not_part_of_the_question(self, house):
        her = Her()
        device = Device(house(her))

        device.listen()
        device.speak(_tone(0.5, HEARING_RATE, hertz=1200))
        device.ask()
        device.hear_reply()

        assert _pitch(her.recordings[0], HEARING_RATE) == pytest.approx(440, abs=15)

    def test_silence_asks_her_nothing(self, house):
        her = Her()
        device = Device(house(her))

        device.listen()
        device.speak(np.zeros(HEARING_RATE, dtype=np.int16))
        time.sleep(0.3)

        assert her.recordings == []

    def test_a_noise_whisper_reads_nothing_in_asks_her_nothing(self, house):
        her = Her()
        her.words = ""
        device = Device(house(her))

        device.ask()
        time.sleep(0.3)
        assert her.asked == []

        her.words = "Et maintenant ?"
        device.ask()
        device.hear_reply()
        assert [text for text, _ in her.asked] == ["Et maintenant ?"]


class TestSheSpeaksAtTheSpeedItIsHeard:
    def test_packets_are_not_poured_out_at_once(self, house):
        """The device holds a couple of seconds: more, and it drops words."""
        her = Her()
        her.render = lambda text, language: iter([(_tone(1.5, 24000), 24000)])
        device = Device(house(her))

        device.ask()
        device.hear_reply()

        times = [at for at, _ in device.audio]
        assert len(times) == 25
        assert times[-1] - times[0] == pytest.approx(1.5 - 6 * 0.06, abs=0.2)

    def test_stop_comes_once_she_has_been_heard(self, house):
        her = Her()
        her.render = lambda text, language: iter([(_tone(0.9, 24000), 24000)])
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m.get("state") == "start")
        began = time.monotonic()
        device.hear_reply()

        assert time.monotonic() - began == pytest.approx(0.9, abs=0.2)

    def test_he_can_cut_her_short(self, house):
        her = Her()
        her.render = lambda text, language: iter([(_tone(4.0, 24000), 24000)])
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m.get("state") == "sentence_start")
        began = time.monotonic()
        device.say({"type": "abort", "reason": "wake_word_detected"})
        device.hear_reply()

        assert time.monotonic() - began < 1.0

    def test_cut_short_she_falls_silent_even_while_still_writing(self, house):
        her = Her(tokens=["Une première phrase entière. "], reply="Une première phrase entière. Fin.")
        her.release.clear()
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m.get("state") == "sentence_start")
        device.say({"type": "abort"})
        device.hear_reply()  # while the reply is still being written

        her.release.set()
        assert [text for text, _ in her.rendered] == ["Une première phrase entière."]


class TestHeCutsHerShort:
    """What he says next is his next question, however long she goes on
    writing the reply he has stopped waiting for."""

    @pytest.fixture
    def cut(self, house):
        """She was speaking, he cut her short, and she is still writing."""
        her = Her(tokens=["Une première phrase entière. "], reply="Une première phrase entière. Fin.")
        her.release.clear()
        device = Device(house(her))
        device.ask()
        device.hear_until(lambda m: m.get("state") == "sentence_start")
        device.say({"type": "abort"})
        device.hear_reply()
        her.tokens, her.reply = [], "Il est midi."
        yield her, device
        her.release.set()

    def test_his_next_question_is_heard_whole_and_answered(self, cut):
        her, device = cut

        device.ask(seconds=1.0)
        _eventually(lambda: len(her.recordings) == 2)
        her.release.set()
        device.hear_reply()

        assert _voiced_seconds(her.recordings[1]) == pytest.approx(1.0, abs=0.1)
        assert [text for text, _ in her.rendered] == ["Une première phrase entière.", "Il est midi."]

    def test_the_end_of_the_old_reply_does_not_cut_his_question(self, cut):
        her, device = cut

        device.listen()
        device.speak(_tone(0.6, HEARING_RATE))
        time.sleep(0.2)
        her.release.set()  # she finishes writing it while he is speaking
        time.sleep(0.2)
        device.speak(np.concatenate([
            _tone(0.6, HEARING_RATE), np.zeros(HEARING_RATE // 2, dtype=np.int16)]))
        device.hear_reply()

        assert _voiced_seconds(her.recordings[1]) == pytest.approx(1.2, abs=0.1)

    def test_the_button_held_while_she_thinks_is_his_next_question(self, house):
        """A device held to talk says nothing of cutting her short: it listens."""
        her = Her()
        her.release.clear()
        device = Device(house(her), mode="manual")

        def hold(seconds):
            device.listen()
            device.speak(_tone(seconds, HEARING_RATE))
            device.say({"type": "listen", "state": "stop"})

        hold(0.5)
        device.hear_until(lambda m: m["type"] == "llm")
        hold(1.0)
        try:
            _eventually(lambda: len(her.asked) == 2)
        finally:
            her.release.set()
        device.hear_reply()

        assert _voiced_seconds(her.recordings[1]) == pytest.approx(1.0, abs=0.1)
        assert len(her.rendered) == 1, "the reply he stopped waiting for is not said"

    def test_a_reply_he_cut_short_fails_out_of_his_sight(self, house):
        her = Her()
        her.release.clear()
        answer, failed = her.answer, threading.Event()

        def broken(*_):
            her.release.wait(5)
            failed.set()
            raise RuntimeError("no model")

        her.answer = broken
        device = Device(house(her))
        device.ask()
        device.hear_until(lambda m: m["type"] == "llm")
        device.say({"type": "abort"})
        time.sleep(0.2)
        her.answer = answer
        her.release.set()
        assert failed.wait(5)

        device.ask()
        device.hear_reply()

        assert "alert" not in {m["type"] for m in device.messages}

    def test_the_voice_he_cut_closes_before_the_next_one_opens(self, house):
        """A "stop" that came late would silence the reply after it."""
        her = Her(reply="La première.")
        synthesised = threading.Event()

        def slow(text, language):
            yield _tone(0.2, 24000), 24000
            if text == "La première.":
                synthesised.wait(5)

        her.render = slow
        device = Device(house(her))
        device.ask()
        device.hear_until(lambda m: m.get("state") == "sentence_start")
        her.reply = "La seconde."
        device.say({"type": "abort"})
        device.ask()
        try:
            _eventually(lambda: len(her.asked) == 2)
            time.sleep(0.2)
        finally:
            synthesised.set()
        device.hear_until(lambda m: m.get("text") == "La seconde.")
        device.hear_reply()

        assert [m["state"] for m in device.messages if m["type"] == "tts"] == [
            "start", "sentence_start", "stop", "start", "sentence_start", "stop"]


class TestHerQuestionThroughARobot:
    """She asks before she acts. His next words through a robot are read as
    the answer, so they have to come from where he heard her ask."""

    @pytest.fixture
    def robots(self, house, monkeypatch):
        """Robots on the real conversation. She asks before every action, and
        whatever is taken for an answer is read as a yes."""
        import jarvis.daemon as daemon
        import jarvis.reply.engine as engine
        from jarvis.memory.conversation import DialogueMemory
        from jarvis.tools.confirmation import CHANNEL_PAROLE, GRANTED

        self.memory = DialogueMemory()
        self.done, self.ended = [], []
        self.breaks_down = False
        # What the model writes before the code asks in its place.
        self.written = ""

        def reply_engine(_db, cfg, _tts, text, conversation, *, origin, on_token, **_options):
            turn = conversation.begin_turn(origin)
            settled = engine.settle_pending_confirmation(
                cfg=cfg, dialogue_memory=conversation, utterance=text, origin=origin)
            if settled.approval is not None:
                self.done.append(settled.action.tool)
                return "C'est fait."
            self._ask(origin, CHANNEL_PAROLE, turn)
            if self.written:
                on_token(self.written)
            if self.breaks_down:
                on_token("Je m'en occupe. Un")
                raise RuntimeError("no model")
            return "Je m'apprête à envoyer un message. Tu valides ?"

        monkeypatch.setattr(daemon, "_global_stop_requested", False)
        monkeypatch.setattr(daemon, "_global_dialogue_memory", self.memory)
        monkeypatch.setattr(daemon, "announce_settled",
                            lambda action, outcome: self.ended.append(outcome))
        monkeypatch.setattr(engine, "run_reply_engine", reply_engine)
        monkeypatch.setattr(engine, "utterance_channel_available", lambda _cfg: True)
        monkeypatch.setattr(engine, "read_approval", lambda _cfg, _words: GRANTED)

        her = Her()
        her.answer = daemon.answer_satellite
        server = house(her)
        return her, lambda name: Device(server, name=name)

    def _ask(self, origin, channel, turn=0, tool="sendMessage"):
        from jarvis.tools.confirmation import PendingAction

        return self.memory.raise_pending(PendingAction.create(
            tool=tool, args={}, risk="action", channel=channel, origin=origin,
            query_redacted="", raised_at_turn=turn, ttl_sec=60))

    def test_what_he_says_once_he_has_heard_it_is_his_answer(self, robots):
        _, robot = robots
        kitchen = robot("kitchen")
        kitchen.ask()
        kitchen.hear_reply()

        kitchen.ask()
        kitchen.hear_reply()

        assert self.done == ["sendMessage"]

    @pytest.mark.parametrize("written", [
        "Je m'apprête à envoyer un message. ",
        "https://x.io/?Jem'apprêteàenvoyerunmessage. ",
    ], ids=["the same words", "the same letters in a link"])
    def test_the_question_he_is_to_approve_is_said_whole(self, robots, written):
        """His yes is worth what he heard, and a link is read as "a page
        under" its site: the letters in it are no words he heard."""
        her, robot = robots
        self.written = written
        kitchen = robot("kitchen")

        kitchen.ask()
        kitchen.hear_reply()

        assert [text for text, _ in her.rendered] == [
            written.strip(), "Je m'apprête à envoyer un message. Tu valides ?"]

    def test_he_can_still_answer_once_the_robot_has_gone_back_to_sleep(self, robots):
        """It hangs up after a silence, and comes back when he wakes it."""
        _, robot = robots
        kitchen = robot("kitchen")
        kitchen.ask()
        kitchen.hear_reply()
        kitchen.link.close()

        kitchen = robot("kitchen")
        kitchen.ask()
        kitchen.hear_reply()

        assert self.done == ["sendMessage"]

    @pytest.mark.parametrize("how", ["cut short", "hung up"])
    def test_a_question_he_stopped_before_its_end_takes_no_answer(self, robots, how):
        her, robot = robots
        said = her.render
        her.render = lambda text, language: iter([(_tone(4.0, 24000), 24000)])
        kitchen = robot("kitchen")
        kitchen.ask()
        kitchen.hear_until(lambda m: m.get("state") == "sentence_start")
        if how == "cut short":
            kitchen.say({"type": "abort"})
            kitchen.hear_reply()
        else:
            kitchen.link.close()
            kitchen = robot("kitchen")

        her.render = said
        kitchen.ask()
        kitchen.hear_reply()

        assert self.done == []
        assert self.ended == ["expiré"], "the ledger and the card hear it is over"

    @pytest.mark.parametrize("how", ["her voice broke", "her voice made no sound", "her reply failed"])
    def test_a_question_that_was_never_said_takes_no_answer(self, robots, how):
        her, robot = robots
        said = her.render

        def broken(text, language):
            raise RuntimeError("no voice")

        kitchen = robot("kitchen")
        if how == "her reply failed":
            self.breaks_down = True
            kitchen.ask()
            kitchen.hear_until(lambda m: m["type"] == "alert")
        else:
            her.render = broken if how == "her voice broke" else lambda *_: iter(())
            kitchen.ask()
            _eventually(lambda: self.memory.peek_pending() is not None)
        time.sleep(0.2)

        self.breaks_down, her.render = False, said
        kitchen.ask()
        kitchen.hear_reply()

        assert self.done == []
        assert self.ended == ["expiré"]

    @pytest.mark.parametrize("names", [("kitchen", "bedroom"), (None, None)],
                             ids=["two names", "no names"])
    def test_a_question_heard_on_one_robot_is_not_answered_on_another(self, robots, names):
        _, robot = robots
        kitchen, bedroom = map(robot, names)
        kitchen.ask()
        kitchen.hear_reply()

        bedroom.ask()
        bedroom.hear_reply()

        assert self.done == []
        assert self.ended == ["expiré"]

    @pytest.mark.parametrize("origin, channel", [("voix", "parole"), (SATELLITE_ORIGIN, "geste")])
    def test_a_question_that_waits_for_something_else_is_left_alone(self, robots, origin, channel):
        """One asked at the computer, and one only a click can answer."""
        _, robot = robots
        waiting = self._ask(origin, channel, tool="readAgenda")
        kitchen = robot("kitchen")

        kitchen.ask()
        kitchen.hear_reply()

        assert self.memory.peek_pending() is waiting
        assert self.done == self.ended == []


class TestItsOwnVolume:
    """He asks the robot to speak up and it does: she tells it to, on the
    connection it opened, and what she says of it is what it says of itself."""

    @pytest.fixture
    def robot(self, house, tmp_path):
        """A robot whose questions are each answered by one call of
        ``setVolume``, made as the reply engine makes it."""
        import dataclasses

        from jarvis.config import load_settings

        self.cfg = dataclasses.replace(load_settings(), db_path=str(tmp_path / "jarvis.db"))
        self.her = Her()
        server = house(self.her)
        return lambda speaker: Device(server, speaker=speaker)

    def _asks(self, device, **args):
        """He asks, and what the call came to once she has answered."""
        from jarvis.tools.registry import run_tool

        results = []

        def answer(text, _language, _on_token, turn):
            results.append(run_tool(
                None, self.cfg, "setVolume", args, "", "", text,
                origin=SATELLITE_ORIGIN, satellite=turn.controls))
            return "Voilà."

        self.her.answer = answer
        device.ask()
        device.hear_reply()
        (result,) = results
        return result

    def test_it_speaks_as_loud_as_he_asks(self, robot):
        speaker = Speaker(volume=50)
        device = robot(speaker)

        louder = self._asks(device, volume="louder")
        at_forty = self._asks(device, volume=40)

        assert speaker.told == [60, 40]
        assert louder.success and "60%" in louder.reply_text
        assert at_forty.success and "40%" in at_forty.reply_text

    def test_what_she_says_is_what_the_robot_says_of_itself(self, robot):
        """A board that goes no louder than 70 is not said to be at 90."""
        speaker = Speaker(volume=50, loudest=70)

        result = self._asks(robot(speaker), volume=90)

        assert "70%" in result.reply_text and "90%" not in result.reply_text

    def test_a_robot_that_offers_nothing_is_asked_nothing(self, robot):
        """An older board has no such tools: a message it does not know is
        not sent to it."""
        device = robot(None)

        result = self._asks(device, volume="louder")

        assert not result.success
        assert not [m for m in device.messages if m["type"] == "mcp"]

    # What it may say in place of having done it, and what she is told of it:
    # nothing here when it depends on what it was asked.
    NOT_DONE = {
        "nothing": (lambda number: [], "it did not answer"),
        "no": (lambda number: [Speaker.refuses(number, "Unknown tool")], "it refused"),
        "neither yes nor no": (lambda number: [{"jsonrpc": "2.0", "id": number}], "it refused"),
        "a result of another shape": (lambda number: [
            {"jsonrpc": "2.0", "id": number, "result": "true"}], "it refused"),
        "false": (lambda number: [Speaker.returns(number, "false")], None),
        "something else": (lambda number: [
            Speaker.returns(number, '{"battery": {"level": 80}}')], None),
        "no number": (lambda number: [
            Speaker.returns(number, '{"audio_speaker": {"volume": "loud"}}')], None),
        "no JSON": (lambda number: [Speaker.returns(number, "{")], None),
    }

    @pytest.mark.parametrize("asked", ["to tell its volume", "to change it", "what it came to"])
    def test_a_robot_that_does_not_do_it_is_not_said_to_have(self, robot, monkeypatch, asked):
        """And the conversation goes on: his next question is answered."""
        monkeypatch.setattr(controls_module, "ANSWER_SEC", 0.5)
        fails_at = ["to tell its volume", "to change it", "what it came to"].index(asked)
        speaker = Speaker()
        obeys = speaker.answers
        device = robot(speaker)

        unusable = "it did not take the volume" if asked == "to change it" else "it did not say how loud"

        for what, (says, why) in self.NOT_DONE.items():
            speaker.volume = 50
            calls = iter([obeys] * fails_at + [lambda call: says(call["id"])])
            speaker.answers = lambda call: next(calls)(call)

            result = self._asks(device, volume="louder")

            assert not result.success, what
            assert (why or unusable) in result.error_message, what

        speaker.answers = obeys
        assert self._asks(device, volume="read").success

    def test_a_robot_that_leaves_is_not_waited_for(self, robot, monkeypatch):
        monkeypatch.setattr(controls_module, "ANSWER_SEC", 30.0)
        from jarvis.tools.registry import run_tool

        results = []
        self.her.answer = lambda text, _language, _on_token, turn: results.append(run_tool(
            None, self.cfg, "setVolume", {"volume": "louder"}, "", "", text,
            origin=SATELLITE_ORIGIN, satellite=turn.controls))
        speaker = Speaker()
        device = robot(speaker)
        device.ask()
        device.speaker = None
        device.hear_until(lambda m: m["type"] == "mcp")

        device.link.close()

        _eventually(lambda: results)
        assert not results[0].success

    def test_an_answer_that_comes_too_late_is_not_taken_for_another(self, robot, monkeypatch):
        monkeypatch.setattr(controls_module, "ANSWER_SEC", 0.5)
        speaker = Speaker(volume=50)
        obeys, late = speaker.answers, []

        def answers(call):
            if not late:
                late.append(Speaker.returns(call["id"], '{"audio_speaker": {"volume": 99}}'))
                return []
            return [*late, *obeys(call)]

        speaker.answers = answers
        device = robot(speaker)
        assert not self._asks(device, volume="read").success

        assert "50%" in self._asks(device, volume="read").reply_text

    def test_what_it_says_unasked_changes_nothing(self, robot):
        speaker = Speaker(volume=50)
        obeys, unasked = speaker.answers, [
            None, [], "true", {}, {"id": None}, {"jsonrpc": "2.0", "id": "1", "result": {}},
            {"jsonrpc": "2.0", "id": 77, "result": {"content": []}},
            {"jsonrpc": "2.0", "method": "notifications/state_changed", "params": {}},
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        ]
        speaker.answers = lambda call: [*unasked, *obeys(call)]
        device = robot(speaker)
        device.say({"type": "mcp"})

        assert "60%" in self._asks(device, volume="louder").reply_text

    def test_his_network_stays_on_the_robot(self, robot, monkeypatch, capfd):
        """The robot gives its volume among everything else it knows of
        itself, the name of his Wi-Fi included."""
        monkeypatch.setattr("jarvis.debug._is_debug_enabled", lambda: True)

        result = self._asks(robot(Speaker()), volume="louder")

        said = capfd.readouterr()
        assert "setVolume" in said.err or "volume" in said.err, "the log says what was done"
        assert HIS_NETWORK not in said.err + said.out + result.reply_text


class TestWhenSomethingGoesWrong:
    def test_he_is_told_when_she_cannot_answer(self, house):
        her = Her()

        def broken(*_):
            raise RuntimeError("the model is away")

        her.answer = broken
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m["type"] == "alert")

        her.answer = Her().answer
        assert device.link.ping().wait(5)

    def test_he_is_told_when_she_is_still_starting(self, house):
        her = Her()

        def starting(_samples):
            raise NotReady("pas encore")

        her.hear = starting
        device = Device(house(her))

        device.ask()

        assert device.hear_until(lambda m: m["type"] == "alert")["message"] == "pas encore"

    def test_he_is_told_when_her_voice_is_broken(self, house, capsys):
        """She did answer, and may have done what he asked: he is not to
        take her silence for a question lost and ask again."""
        her = Her()
        said = her.render

        def broken(text, language):
            raise RuntimeError("no Piper voice")

        her.render = broken
        device = Device(house(her))

        device.ask()
        told = device.hear_until(lambda m: m["type"] == "alert")

        assert "J'ai répondu" in told["message"] and "voix" in told["message"]
        assert "no Piper voice" in capsys.readouterr().out, "why is for the computer to say"

        her.render = said
        device.ask()
        device.hear_reply()

    @pytest.mark.parametrize("reply", ["👍", None], ids=["nothing to pronounce", "no reply"])
    def test_a_turn_with_nothing_to_say_puts_the_thinking_face_away(self, house, reply):
        her = Her(reply=reply)
        her.render = lambda *_: iter(())
        device = Device(house(her))

        device.ask()
        device.hear_until(lambda m: m.get("emotion") == "thinking")

        after = device.hear_until(lambda _: True)
        assert (after["type"], after.get("emotion")) == ("llm", "neutral")

    def test_stopped_before_her_first_word_she_no_longer_looks_busy(self, house):
        """A device woken while she thinks stays in the same state, and keeps
        the face it was given."""
        her = Her()
        her.release.clear()
        device = Device(house(her))
        device.ask()
        device.hear_until(lambda m: m.get("emotion") == "thinking")

        device.say({"type": "abort"})
        try:
            after = device.hear_until(lambda _: True)
        finally:
            her.release.set()

        assert (after["type"], after.get("emotion")) == ("llm", "neutral")

    def test_a_sentence_that_cannot_be_spoken_does_not_cost_the_others(self, house):
        her = Her(tokens=["Cette phrase se casse. ", "Celle-ci passe bien. "],
                  reply="Cette phrase se casse. Celle-ci passe bien.")
        speak = her.render

        def fragile(text, language):
            if "casse" in text:
                raise RuntimeError("no")
            yield from speak(text, language)

        her.render = fragile
        device = Device(house(her))

        device.ask()
        device.hear_reply()

        said = [m["text"] for m in device.messages if m.get("state") == "sentence_start"]
        assert said == ["Celle-ci passe bien."]

    @pytest.mark.parametrize("rubbish", [
        "not json", "[]", '{"type": 3}', '{"no": "type"}',
        pytest.param("[" * 100_000, id="nested without end")])
    def test_rubbish_does_not_end_the_conversation(self, house, rubbish):
        her = Her()
        device = Device(house(her))

        device.link.send(rubbish)
        device.link.send(b"\x00\x01")
        device.listen()
        device.link.send(b"\xff" * 40)
        device.ask()
        device.hear_reply()

        assert len(her.asked) == 1

    def test_a_device_that_leaves_takes_its_question_with_it(self, house):
        her = Her()
        her.release.clear()
        wanted_after = []
        answer = her.answer

        def watched(text, language, on_token, turn):
            answer(text, language, on_token, turn)
            wanted_after.append(turn.wanted())

        her.answer = watched
        server = house(her)
        device = Device(server)
        device.ask()
        device.hear_until(lambda m: m["type"] == "stt")
        assert server.talking()

        device.link.close()
        _eventually(lambda: not server.talking())
        her.release.set()

        _eventually(lambda: wanted_after == [False])
        assert her.rendered == []

    def test_the_conversation_ends_when_nobody_speaks(self, house, monkeypatch):
        monkeypatch.setattr(session_module, "IDLE_CLOSE_SEC", 0.2)
        device = Device(house(Her()))

        with pytest.raises(ConnectionClosed):
            device.link.recv(timeout=5)


def _eventually(check, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.01)


# ── The doors ────────────────────────────────────────────────────────────


class TestTheDoors:
    def test_a_device_is_sent_where_it_can_reach_her(self, house):
        server = house(Her())
        request = _config_request(
            server, host="192.168.1.20:8003", body={"application": {"version": "2.4.1"}})

        given = json.load(urllib.request.urlopen(request, timeout=5))

        assert given["websocket"] == {
            "url": f"ws://192.168.1.20:{server.voice_port}/xiaozhi/v1/", "token": KEY}
        # Its own version back, so it never looks for an update.
        assert given["firmware"] == {"version": "2.4.1", "url": ""}
        assert abs(given["server_time"]["timestamp"] / 1000 - time.time()) < 60
        assert "activation" not in given and "mqtt" not in given

    @pytest.mark.parametrize("described", [
        pytest.param(b"not json", id="not json"), pytest.param(b"[]", id="a list"),
        pytest.param(b"[" * 60_000, id="nested without end")])
    def test_a_device_that_describes_itself_badly_is_sent_there_too(self, house, described):
        request = _config_request(house(Her()))
        request.data = described

        given = json.load(urllib.request.urlopen(request, timeout=5))

        assert given["websocket"]["token"] == KEY
        assert given["firmware"]["version"] == "0.0.0"

    @pytest.mark.parametrize("key", ["wrong", "", KEY[:-1], KEY + "x"])
    def test_without_the_key_there_is_no_configuration(self, house, key):
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(_config_request(house(Her()), key=key), timeout=5)

        assert refused.value.code == 404
        assert KEY not in refused.value.read().decode()

    @pytest.mark.parametrize("host", ["evil.test/x", "a b", "x@y"])
    def test_an_address_that_is_not_one_is_not_repeated(self, house, host):
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(_config_request(house(Her()), host=host), timeout=5)

        assert refused.value.code == 400

    @pytest.mark.parametrize("headers", [
        {}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}, {"Authorization": "Basic " + KEY}])
    def test_without_the_key_nobody_talks_to_her(self, house, headers):
        her = Her()
        server = house(her)

        with pytest.raises(InvalidStatus) as refused:
            with connect(f"ws://127.0.0.1:{server.voice_port}/xiaozhi/v1/", additional_headers=headers):
                pass

        assert refused.value.response.status_code == 401
        assert not server.talking()

    @pytest.mark.parametrize("address, nearby", [
        ("127.0.0.1", True), ("192.168.1.7", True), ("10.0.0.3", True), ("::1", True),
        ("fe80::1%eth0", True), ("::ffff:192.168.1.7", True),
        ("8.8.8.8", False), ("::ffff:8.8.8.8", False), ("2a00:1450::1", False), ("rubbish", False)])
    def test_only_the_local_network_is_let_in(self, address, nearby):
        assert _is_nearby(address) is nearby

    @pytest.mark.parametrize("taken", ["voice_port", "config_port"])
    def test_a_port_already_taken_opens_neither_door(self, house, taken):
        """And says so at once: this runs while she starts."""
        first = house(Her())
        ports = {"voice_port": 0, "config_port": 0, taken: getattr(first, taken)}
        second = SatelliteServer(
            host="127.0.0.1", key=KEY, new_session=lambda *_: None, **ports)

        with pytest.raises(OSError):
            second.start()
        second.stop()

    @pytest.mark.parametrize("door", ["voice_port", "config_port"])
    @pytest.mark.parametrize("family, address", [
        pytest.param(socket.AF_INET, "127.0.0.1", id="loopback"),
        pytest.param(socket.AF_INET6, "::", id="ipv6", marks=windows_only),
        pytest.param(socket.AF_INET6, "::1", id="ipv6 loopback", marks=windows_only)])
    def test_a_port_another_program_holds_at_another_address_is_taken(self, family, address, door):
        """Docker publishes a port on the IPv6 side, a development server on
        the loopback alone. Windows lets the same port be opened beside them,
        and which of the two is then reached depends on who calls."""
        with socket.socket(family, socket.SOCK_STREAM) as other:
            try:
                other.bind((address, 0))
            except OSError:
                pytest.skip("this machine has no such address")
            other.listen()
            ports = {"voice_port": 0, "config_port": 0, door: other.getsockname()[1]}
            server = SatelliteServer(
                host="0.0.0.0", key=KEY, new_session=lambda *_: None, **ports)
            try:
                with pytest.raises(OSError):
                    server.start()
            finally:
                server.stop()

    def test_closing_hangs_up_on_whoever_is_talking(self, house):
        her = Her()
        her.release.clear()
        server = house(her)
        device = Device(server)
        device.ask()
        device.hear_until(lambda m: m["type"] == "stt")

        began = time.monotonic()
        server.stop()

        assert time.monotonic() - began < 3
        with pytest.raises(ConnectionClosed):
            while True:
                device.link.recv(timeout=5)
        her.release.set()

    def test_the_key_is_made_once_and_kept(self, tmp_path):
        path = tmp_path / "her" / "satellite.key"

        key = read_or_create_key(path)

        assert len(key) >= 32
        assert read_or_create_key(path) == key

    def test_a_key_file_that_cannot_be_read_does_not_tell_what_it_holds(self, tmp_path):
        """What goes wrong as she starts is written to the console and the log."""
        path = tmp_path / "satellite.key"
        path.write_bytes(KEY.encode() + b"\xff")

        with pytest.raises(ValueError) as told:
            read_or_create_key(path)

        assert "satellite.key" in str(told.value)
        assert KEY not in repr(told.value)
        assert told.value.__suppress_context__, "the error it comes from carries the whole file"


class TestCallersWithoutTheKey:
    """They cost her threads before she knows who they are: only so many are
    let in, for only so long, and none of them closes a door."""

    @pytest.fixture
    def knock(self):
        """Callers who connect and say nothing."""
        callers = []

        def knock(port):
            callers.append(socket.create_connection(("127.0.0.1", port), timeout=5))
            return callers[-1]

        yield knock
        for caller in callers:
            caller.close()

    @pytest.mark.parametrize("door", ["voice_port", "config_port"])
    def test_a_crowd_costs_her_a_handful_of_threads(self, house, knock, door):
        port = getattr(house(Her()), door)
        before = threading.active_count()

        for _ in range(40):
            knock(port)
        time.sleep(0.5)

        assert threading.active_count() - before < 12

    def test_he_is_let_in_once_the_crowd_has_gone(self, house, knock):
        server = house(Her())
        crowd = [knock(port) for port in (server.voice_port, server.config_port) for _ in range(20)]
        time.sleep(0.2)
        for caller in crowd:
            caller.close()

        def let_in():
            with contextlib.suppress(OSError, EOFError, InvalidHandshake):
                return Device(server).hello["type"] == "hello"

        _eventually(let_in)

    def test_one_address_does_not_take_every_place(self):
        doorstep = server_module._Doorstep()

        places = [doorstep.admits(object(), "192.168.1.66") for _ in range(50)]

        assert any(places) and not all(places)
        assert doorstep.admits(object(), "192.168.1.7")

    def test_many_addresses_are_still_only_so_many(self):
        doorstep = server_module._Doorstep()

        places = [doorstep.admits(object(), f"192.168.1.{n}") for n in range(1, 200)]

        assert 0 < sum(places) < 50

    def test_a_request_sent_a_byte_at_a_time_is_cut_off(self, house, knock, monkeypatch):
        monkeypatch.setattr(server_module, "_ASK_WITHIN_SEC", 0.5, raising=False)
        caller = knock(house(Her()).config_port)
        began = time.monotonic()

        with pytest.raises(OSError):
            while time.monotonic() - began < 4:
                caller.sendall(b"G")
                time.sleep(0.05)

        assert time.monotonic() - began < 2

    def test_a_caller_lost_on_the_doorstep_does_not_close_the_voice_door(self, house, monkeypatch):
        server = house(Her())
        port, accept, lost = server.voice_port, socket.socket.accept, []

        def flaky(door):
            caller, address = accept(door)
            if door.getsockname()[1] == port and not lost:
                caller.close()
                lost.append(address)
                raise ConnectionResetError("gone before it was answered")
            return caller, address

        monkeypatch.setattr(socket.socket, "accept", flaky)
        with contextlib.suppress(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
        _eventually(lambda: lost)

        assert Device(server).hello["type"] == "hello"

    def test_she_does_not_wait_for_a_silent_caller_to_shut_down(self, house, knock, monkeypatch):
        """Her memory is saved after the doors close."""
        monkeypatch.setattr(server_module, "_STOP_WAIT_SEC", 0.5, raising=False)
        server = house(Her())
        knock(server.voice_port)
        time.sleep(0.2)
        began = time.monotonic()

        server.stop()

        assert time.monotonic() - began < 2

    @pytest.mark.parametrize("door", ["voice_port", "config_port"])
    def test_a_caller_who_hangs_up_midway_is_not_worth_a_traceback(self, house, knock, capfd, door):
        caller = knock(getattr(house(Her()), door))
        caller.sendall(b"GET /xiaozhi/")
        time.sleep(0.1)
        # Hung up on rather than closed: the other side reads an error.
        caller.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                          struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
        caller.close()
        time.sleep(0.3)

        assert "Traceback" not in capfd.readouterr().err

    def test_from_further_than_the_local_network_the_key_opens_neither_door(self, house, monkeypatch):
        server = house(Her())
        monkeypatch.setattr(server_module, "_is_nearby", lambda _address: False)

        with pytest.raises(OSError):
            urllib.request.urlopen(_config_request(server), timeout=5)
        with pytest.raises((OSError, EOFError, InvalidHandshake)):
            connect(f"ws://127.0.0.1:{server.voice_port}/xiaozhi/v1/",
                    additional_headers={"Authorization": f"Bearer {KEY}"}).__enter__()

        assert not server.talking()


# ── The frames ───────────────────────────────────────────────────────────


class TestFrames:
    @pytest.mark.parametrize("version", [1, 2, 3])
    def test_a_packet_survives_the_journey(self, version):
        assert protocol.unpack_audio(protocol.pack_audio(b"opus", version, 60), version) == b"opus"

    @pytest.mark.parametrize("version, size", [(2, 16), (3, 4)])
    def test_the_header_has_the_size_the_firmware_reads(self, version, size):
        assert len(protocol.pack_audio(b"", version)) == size

    @pytest.mark.parametrize("version", [2, 3])
    def test_a_frame_that_lies_about_its_length_is_dropped(self, version):
        honest = protocol.pack_audio(b"opus", version)

        assert protocol.unpack_audio(honest[:-1], version) is None
        assert protocol.unpack_audio(honest[:3], version) is None

    def test_a_strange_hello_falls_back_to_the_usual(self):
        assert protocol.parse_hello(
            {"type": "hello", "version": 9, "audio_params": {"sample_rate": "loud"}},
        ) == protocol.Hello()


class TestWhereAnUtteranceEnds:
    def test_a_short_knock_opens_nothing(self):
        utterance = _utterance()

        assert utterance.feed(np.concatenate([
            _tone(0.06, HEARING_RATE), np.zeros(HEARING_RATE, dtype=np.int16)])) is None
        assert not utterance.speaking

    def test_someone_who_never_stops_is_answered_anyway(self):
        utterance = _utterance(longest_ms=1000)

        said = utterance.feed(_tone(3.0, HEARING_RATE))

        assert len(said) / HEARING_RATE == pytest.approx(1.0, abs=0.05)

    def test_the_first_syllable_is_kept(self):
        """The detector takes a moment to believe it: that moment is speech."""
        utterance = _utterance()

        said = utterance.feed(np.concatenate([
            _tone(0.6, HEARING_RATE), np.zeros(HEARING_RATE, dtype=np.int16)]))

        assert (np.abs(said) > 500).sum() > 0.85 * 0.6 * HEARING_RATE


class TestTheDetectorHearsVoicesNotNoise:
    """The real detector, in a process of its own: the suite's loads no
    inference library (``native_guard.py``)."""

    @pytest.fixture(scope="class")
    def heard(self):
        root = Path(__file__).resolve().parent
        done = subprocess.run(
            [sys.executable, str(root / "satellite_detector_probe.py")],
            env={**os.environ, "PYTHONPATH": str(root.parent / "src")},
            capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.splitlines()[-1])

    @pytest.mark.parametrize("hiss", ["0", "40", "300"])
    def test_the_end_is_found_over_the_hiss_of_a_cheap_microphone(self, heard, hiss):
        assert heard["voice"][hiss] is not None, "she would still be waiting"
        assert 2.0 < heard["voice"][hiss] < 3.6

    def test_noise_alone_is_nobody_talking(self, heard):
        assert heard["noise_opens_an_utterance"] is False

    def test_without_its_files_the_microphones_detector_takes_over(self, monkeypatch):
        import faster_whisper.vad

        from jarvis.satellite.audio import WebRtcDetector, voice_detector

        def missing():
            raise RuntimeError("no model file")

        monkeypatch.setattr(faster_whisper.vad, "get_vad_model", missing)
        detector = voice_detector(2)

        assert isinstance(detector, WebRtcDetector)
        assert detector(np.zeros(detector.samples, dtype=np.int16)) is False


# ── In the daemon ────────────────────────────────────────────────────────


class TestTheEarsAreTheListeners:
    def _listener(self, segments, language="fr"):
        def transcribe(audio, **options):
            self.audio, self.options = audio, options
            return iter(segments), types.SimpleNamespace(language=language)

        return types.SimpleNamespace(
            model=types.SimpleNamespace(transcribe=transcribe), _whisper_backend="faster-whisper",
            _mlx_model_repo=None, transcribe_lock=threading.Lock())

    def _segment(self, text, no_speech=0.0):
        return types.SimpleNamespace(text=text, no_speech_prob=no_speech, avg_logprob=-0.2)

    def test_the_words_come_back_with_their_language(self):
        from jarvis.satellite.brain import SharedEars

        ears = SharedEars(
            self._listener([self._segment(" Bonjour,"), self._segment(" ça va ?")]),
            types.SimpleNamespace(whisper_language="fr", whisper_vad=True))

        assert ears(_tone(0.1, HEARING_RATE)) == Heard("Bonjour, ça va ?", "fr")
        assert self.audio.dtype == np.float32 and np.abs(self.audio).max() <= 1.0
        assert self.options["language"] == "fr"

    def test_a_sentence_invented_out_of_silence_is_dropped(self):
        from jarvis.satellite.brain import SharedEars

        ears = SharedEars(
            self._listener([self._segment("Sous-titres par personne", no_speech=0.9)]),
            types.SimpleNamespace(whisper_no_speech_threshold=0.5))

        assert ears(_tone(0.1, HEARING_RATE)).text == ""

    def test_before_whisper_is_loaded_she_says_so(self):
        from jarvis.satellite.brain import SharedEars

        with pytest.raises(NotReady):
            SharedEars(self._not_loaded(starting=True), types.SimpleNamespace())(
                _tone(0.1, HEARING_RATE))

    def test_once_whisper_will_never_load_she_does_not_ask_him_to_wait(self):
        """The listener has ended without it, and said why on the console."""
        from jarvis.satellite.brain import SharedEars

        with pytest.raises(RuntimeError, match="Whisper"):
            SharedEars(self._not_loaded(starting=False), types.SimpleNamespace())(
                _tone(0.1, HEARING_RATE))

    def _not_loaded(self, starting):
        return types.SimpleNamespace(
            model=None, _whisper_backend=None, is_alive=lambda: starting)


class TestHerAnswer:
    @pytest.fixture
    def daemon(self, monkeypatch):
        import jarvis.daemon as daemon
        import jarvis.reply.engine as engine

        self.calls = []
        monkeypatch.setattr(daemon, "_global_stop_requested", False)
        monkeypatch.setattr(daemon, "_global_dialogue_memory", "the shared conversation")
        monkeypatch.setattr(engine, "run_reply_engine", lambda *args, **kw: self.calls.append((args, kw)) or "Oui.")
        return daemon

    def test_it_is_the_same_conversation_as_the_microphone(self, daemon):
        reply = daemon.answer_satellite("Tu te souviens ?", "fr", None, Turn("a robot"))

        ((args, options),) = self.calls
        assert reply == "Oui."
        assert args[2] is None, "the computer must not speak the robot's reply"
        assert args[4] == "the shared conversation"
        assert options["origin"] == SATELLITE_ORIGIN and options["language"] == "fr"

    def test_she_can_act_on_the_robot_he_is_speaking_through(self, daemon):
        its_controls = object()

        daemon.answer_satellite("Parle plus fort", "fr", None, Turn("a robot", its_controls))

        ((_args, options),) = self.calls
        assert options["satellite"] is its_controls

    def test_it_waits_its_turn(self, daemon):
        with daemon.query_lock():
            asking = threading.Thread(
                target=daemon.answer_satellite, args=("Et moi ?", "fr", None, Turn("a robot")))
            asking.start()
            time.sleep(0.1)
            assert self.calls == []
        asking.join(5)
        assert len(self.calls) == 1

    def test_a_question_nobody_waits_on_is_not_run(self, daemon):
        turn = Turn("a robot")
        turn.off.set()

        assert daemon.answer_satellite("Allô ?", "fr", None, turn) is None
        assert self.calls == []

    def test_new_code_waits_for_the_conversation_to_end(self, daemon, monkeypatch):
        from jarvis.state import JarvisState

        monkeypatch.setattr(daemon, "get_jarvis_state",
                            lambda: types.SimpleNamespace(state=JarvisState.IDLE))
        monkeypatch.setattr(daemon, "_global_dialogue_memory", None)
        monkeypatch.setattr(daemon, "_global_routine_runner", None)
        talking = types.SimpleNamespace(talking=lambda: True)
        monkeypatch.setattr(daemon, "_global_satellites", talking)
        assert daemon._nothing_in_hand() is False

        talking.talking = lambda: False
        assert daemon._nothing_in_hand() is True

    @pytest.fixture
    def opened(self, daemon, monkeypatch, tmp_path):
        """The doors as the daemon opens them, on ports the system picks, for
        the holder of the key beside her database."""
        import dataclasses

        from jarvis.config import load_settings

        (tmp_path / "satellite.key").write_text(KEY, encoding="utf-8")
        cfg = dataclasses.replace(
            load_settings(), satellite_enabled=True, satellite_host="127.0.0.1",
            satellite_voice_port=0, satellite_config_port=0,
            db_path=str(tmp_path / "jarvis.db"))
        listener = types.SimpleNamespace(
            model=types.SimpleNamespace(transcribe=lambda _audio, **_options: (
                iter([types.SimpleNamespace(text="Quelle heure est-il ?", no_speech_prob=0.0)]),
                types.SimpleNamespace(language="fr"))),
            _whisper_backend="faster-whisper", transcribe_lock=threading.Lock())
        servers = []

        def open_doors(render, *, computer_speaks_with_it=False):
            from jarvis.output.tts import PiperTTS

            voice = PiperTTS(enabled=True)
            monkeypatch.setattr(voice, "render", render)
            others = [] if computer_speaks_with_it else [voice]
            monkeypatch.setattr(daemon, "build_tts_engine", lambda _cfg: others.pop())
            servers.append(daemon.start_satellites(
                cfg, listener, voice if computer_speaks_with_it else None))
            return servers[-1]

        yield open_doors
        for server in servers:
            server.stop()

    @pytest.mark.parametrize("computer_speaks_with_it", [True, False],
                             ids=["the computer's Piper voice", "a Piper voice of their own"])
    def test_a_robot_is_heard_answered_and_spoken_to(self, opened, capsys, computer_speaks_with_it):
        her = Her()
        device = Device(opened(her.render, computer_speaks_with_it=computer_speaks_with_it),
                        mode="manual")

        device.listen()
        device.speak(_tone(0.6, HEARING_RATE))
        device.say({"type": "listen", "state": "stop"})
        device.hear_reply()

        ((asked, options),) = self.calls
        assert asked[3] == "Quelle heure est-il ?" and options["origin"] == SATELLITE_ORIGIN
        assert [m["text"] for m in device.messages if m.get("state") == "sentence_start"] == ["Oui."]
        assert len(device.played()) > 0
        said = capsys.readouterr().out
        assert "Satellites on" in said and "⚠️" not in said
        assert KEY not in said

    @pytest.mark.parametrize("computer_speaks_with_it", [True, False],
                             ids=["the computer's Piper voice", "a Piper voice of their own"])
    def test_with_no_voice_for_them_the_console_says_so_from_the_start(
            self, opened, capsys, computer_speaks_with_it):
        """Rather than leave him to find a robot that never says a word."""
        def broken(_text, _language=None):
            raise RuntimeError("Failed to download voice: fr_FR-someone")

        opened(broken, computer_speaks_with_it=computer_speaks_with_it)

        said = []
        _eventually(lambda: said.append(capsys.readouterr().out) or "fr_FR-someone" in "".join(said))
        (line,) = [line for line in "".join(said).splitlines() if "fr_FR-someone" in line]
        assert "⚠️" in line and "voice" in line

    def test_doors_that_cannot_open_do_not_stop_her(self, daemon, monkeypatch, capsys):
        import dataclasses

        from jarvis.config import load_settings
        from jarvis.satellite import server

        def taken(_self):
            raise OSError("address already in use")

        monkeypatch.setattr(server.SatelliteServer, "start", taken)
        monkeypatch.setattr(server, "read_or_create_key", lambda path: KEY)
        cfg = dataclasses.replace(load_settings(), satellite_enabled=True)

        assert daemon.start_satellites(cfg, None, None) is None
        said = capsys.readouterr().out
        assert "address already in use" in said and KEY not in said

    @pytest.mark.parametrize("written, read", [
        (9000, 9000), ("9000", 9000), (80, 8000), (70000, 8000), ("door", 8000), (None, 8000)])
    def test_a_port_nothing_can_listen_on_is_not_used(self, daemon, written, read):
        from jarvis.config import _port

        assert _port(written, 8000) == read

    def test_off_opens_no_port(self, daemon):
        from jarvis.config import load_settings

        cfg = load_settings()
        assert cfg.satellite_enabled is False
        assert daemon.start_satellites(cfg, None, None) is None


class Room:
    """One room, with the computer's microphone in it and any number of
    robots: whatever is said there, each of them hears."""

    def __init__(self, listener, her_voice, server):
        self.listener, self.her_voice, self.server = listener, her_voice, server
        self.asked: list = []
        self.release = threading.Event()
        self.release.set()

    def answer(self, _db, _cfg, _tts, text, _memory, **options):
        """Stands in for the reply engine."""
        self.asked.append((options["origin"], text))
        self.release.wait(5)
        return "Il est midi."

    def questions(self):
        """All she was asked, once she has answered it, and through what:
        ``voix`` is the computer's microphone."""
        _eventually(lambda: self.listener._replies_owed == 0)
        return self.asked

    def robot(self, name="a robot"):
        return Device(self.server, mode="manual", name=name)

    def robot_hears(self, robot):
        robot.listen()
        robot.speak(_tone(0.6, HEARING_RATE))
        robot.say({"type": "listen", "state": "stop"})
        robot.hear_reply()

    def goes_to_sleep(self, robot):
        connected = len(self.server._sessions)
        robot.link.close()
        _eventually(lambda: len(self.server._sessions) < connected)

    def computer_hears(self, words, started=None, ended=None):
        """He says it, and then nothing more."""
        from test_hot_window_input import _whisper_hears

        started = time.time() if started is None else started
        ended = started + 1 if ended is None else ended
        _whisper_hears(self.listener, words, started=started, level=0.02, closed=ended)
        self.listener._check_query_timeout(ended + 10)


class TestTheRobotHasTheFloor:
    @pytest.fixture
    def room(self, monkeypatch, tmp_path):
        """The computer listening and the doors open, as the daemon has them."""
        import dataclasses

        import jarvis.daemon as daemon
        import jarvis.reply.engine as engine
        from jarvis.config import load_settings
        from jarvis.output.tts import PiperTTS
        from test_hot_window_input import _create_listener

        listener, her_voice = _create_listener()
        her_voice.voice_delay.return_value = her_voice.quiet_tail.return_value = 0.0
        voice = PiperTTS(enabled=True)
        monkeypatch.setattr(voice, "render", Her().render)
        monkeypatch.setattr(daemon, "_global_stop_requested", False)
        monkeypatch.setattr(daemon, "_global_dialogue_memory", None)
        (tmp_path / "satellite.key").write_text(KEY, encoding="utf-8")
        room = Room(listener, her_voice, daemon.start_satellites(dataclasses.replace(
            load_settings(), satellite_enabled=True, satellite_host="127.0.0.1",
            satellite_voice_port=0, satellite_config_port=0,
            db_path=str(tmp_path / "jarvis.db")), listener, voice))
        monkeypatch.setattr(engine, "run_reply_engine", room.answer)
        listener._start_replies()
        yield room
        room.release.set()
        room.server.stop()
        listener.stop()

    def test_what_he_says_to_it_is_answered_once(self, room):
        """He names her while he talks to the robot. The computer took it for
        a call, answered that it could not set the volume, and the robot took
        that voice for his."""
        robot = room.robot()

        room.computer_hears("Jarvis, monte le son")
        room.robot_hears(robot)

        assert room.questions() == [(SATELLITE_ORIGIN, "Jarvis, monte le son")]

    def test_nor_is_it_taken_for_the_question_the_computer_waits_for(self, room):
        """He calls her by her name alone, and the computer waits for his
        question. He wakes the robot and asks it there: the computer has
        nothing to stop, so it does not read what he says."""
        from test_hot_window_input import _whisper_hears

        called = time.time()
        _whisper_hears(room.listener, "Jarvis ?", started=called - 1, level=0.02, closed=called)
        robot = room.robot()
        assert room.listener.state_manager.is_collecting()

        room.computer_hears("Quelle heure est-il ?")
        room.robot_hears(robot)

        assert room.questions() == [(SATELLITE_ORIGIN, "Quelle heure est-il ?")]
        room.listener.model.transcribe.assert_called_once()

    @pytest.mark.parametrize("robot_awake", [False, True])
    def test_nor_is_it_taken_for_a_reply_to_the_computer(self, room, robot_awake):
        """Just after the computer has spoken, it needs no name to answer."""
        from test_hot_window_input import (
            _install_intent_judge, _make_judgment, _simulate_tts_finish,
            _wait_for_hot_window_active)

        _install_intent_judge(room.listener, _make_judgment(query="oui"))
        _simulate_tts_finish(room.listener)
        assert _wait_for_hot_window_active(room.listener)
        if robot_awake:
            room.robot()

        room.computer_hears("Oui")

        assert room.questions() == ([] if robot_awake else [("voix", "oui")])

    def test_the_computer_answers_as_soon_as_the_robot_sleeps(self, room):
        robot = room.robot()
        room.computer_hears("Jarvis, quelle heure est-il ?")
        room.goes_to_sleep(robot)

        room.computer_hears("Jarvis, quel temps fait-il ?")

        assert room.questions() == [("voix", "quel temps fait-il ?")]

    def test_one_robot_asleep_does_not_take_the_floor_from_another(self, room):
        kitchen, _bedroom = room.robot("the kitchen"), room.robot("the bedroom")
        room.goes_to_sleep(kitchen)

        room.computer_hears("Jarvis, quelle heure est-il ?")

        assert room.questions() == []

    @pytest.mark.parametrize("begins, ends, to_the_computer", [
        ("before it wakes", "before it wakes", True),
        ("before it wakes", "while it listens", False),
        ("while it listens", "after it sleeps", False),
        ("after it sleeps", "after it sleeps", True),
    ])
    def test_he_was_talking_to_whoever_was_awake(self, room, begins, ends, to_the_computer):
        """At that moment, and not when the computer gets to what it heard:
        by then a robot has gone to sleep, and another woken and gone too."""
        moments = {}

        def now(name):
            time.sleep(0.05)
            moments[name] = time.time()
            time.sleep(0.05)

        now("before it wakes")
        kitchen = room.robot("the kitchen")
        now("while it listens")
        room.goes_to_sleep(kitchen)
        now("after it sleeps")
        room.goes_to_sleep(room.robot("the bedroom"))

        room.computer_hears("Jarvis, quelle heure est-il ?", moments[begins], moments[ends] + 0.01)

        assert room.questions() == ([("voix", "quelle heure est-il ?")] if to_the_computer else [])

    def test_the_robot_does_not_wait_for_the_computer_to_read_it(self, room):
        """They share one Whisper, which reads one recording at a time."""
        robot = room.robot()

        room.computer_hears("Jarvis, quelle heure est-il ?")
        room.robot_hears(robot)

        room.listener.model.transcribe.assert_called_once()

    def test_what_was_said_to_it_does_not_come_back_later(self, room):
        """With each call, the judge reads the last two minutes of the room."""
        from test_hot_window_input import _install_intent_judge, _make_judgment, _prompt_shown_to

        judge = _install_intent_judge(room.listener, _make_judgment(query="quelle heure est-il ?"))
        robot = room.robot()
        room.computer_hears("Supprime la liste de courses")
        room.goes_to_sleep(robot)

        room.computer_hears("Jarvis, quelle heure est-il ?")

        assert "heure" in _prompt_shown_to(judge) and "courses" not in _prompt_shown_to(judge)

    @pytest.mark.parametrize("words, stopped", [("Stop", True), ("Jarvis, et demain ?", False)])
    def test_a_reply_the_computer_is_saying_can_still_be_stopped(self, room, words, stopped):
        """It was answering him when he woke the robot."""
        room.her_voice.is_speaking.return_value = True
        room.robot()

        room.computer_hears(words)

        assert room.her_voice.interrupt.called is stopped
        assert room.questions() == []

    @pytest.mark.parametrize("words, stopped", [
        ("Stop", True), ("Jarvis, et demain ?", False), ("Comment on stoppe un minuteur ?", False)])
    def test_so_can_one_it_is_preparing(self, room, words, stopped):
        room.release.clear()
        room.computer_hears("Jarvis, quelle heure est-il ?")
        _eventually(lambda: room.asked)
        room.robot()

        room.computer_hears(words)
        room.release.set()

        assert room.questions() == [("voix", "quelle heure est-il ?")]
        assert room.her_voice.speak.called is not stopped


class TestThePiperVoiceHandedOver:
    def _engine(self, monkeypatch, chunks):
        from jarvis.output.tts import PiperTTS

        engine = PiperTTS(enabled=True)
        said = []

        def synthesize(text, _config):
            said.append(text)
            return [types.SimpleNamespace(audio_int16_array=c) for c in chunks]

        monkeypatch.setattr(engine, "_voice_for", lambda language: (
            types.SimpleNamespace(synthesize=synthesize), 22050))
        return engine, said

    def test_it_comes_as_samples_and_plays_nowhere(self, monkeypatch):
        chunk = _tone(0.1, 22050)
        engine, said = self._engine(monkeypatch, [chunk])

        ((samples, rate),) = list(engine.render("Il est **midi**.", "fr"))

        assert rate == 22050 and np.array_equal(samples, chunk)
        assert said == ["Il est midi."]
        assert not engine.is_speaking() and engine._thread is None

    def test_without_a_voice_it_says_why(self, monkeypatch):
        from jarvis.output.tts import PiperTTS

        engine = PiperTTS(enabled=True)
        monkeypatch.setattr(engine, "_load_voice_file", lambda *_args, **_options: (
            None, 0, "Failed to download voice: fr_FR-someone"))

        with pytest.raises(RuntimeError, match="Failed to download voice: fr_FR-someone"):
            list(engine.render("Bonjour.", "fr"))
