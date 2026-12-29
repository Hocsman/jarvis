"""📡 A small device on the network talks to her and she talks back.

The device here is a real client: it reads its configuration over HTTP,
connects over a WebSocket with the key it was given, and exchanges real Opus.
Only what needs a model is stood in for: hearing, answering and the voice.
"""

from __future__ import annotations

import json
import os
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
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from jarvis.satellite import SATELLITE_ORIGIN, protocol
from jarvis.satellite import session as session_module
from jarvis.satellite.audio import HEARING_RATE, OpusDecoder, OpusEncoder, Utterance
from jarvis.satellite.server import SatelliteServer, _is_nearby, read_or_create_key
from jarvis.satellite.session import Brain, Heard, NotReady, Session

pytestmark = pytest.mark.unit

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
        self.rendered: list = []
        self.words = "Quelle heure est-il ?"
        self.release = threading.Event()
        self.release.set()

    def hear(self, samples):
        self.recordings.append(samples)
        return Heard(self.words, self.language)

    def answer(self, text, language, on_token, wanted):
        self.asked.append((text, language))
        for token in self.tokens:
            on_token(token)
        self.release.wait(5)
        return self.reply if wanted() else None

    def render(self, text, language):
        self.rendered.append((text, language))
        yield _tone(0.2, 22050), 22050

    @property
    def brain(self) -> Brain:
        return Brain(hear=self.hear, answer=self.answer, render=self.render)


@pytest.fixture
def house():
    """Her server, open on ports the system picked."""
    opened = []

    def open_house(her, **utterance):
        server = SatelliteServer(
            host="127.0.0.1", voice_port=0, config_port=0, key=KEY,
            new_session=lambda link, version: Session(
                link, her.brain, _utterance(**utterance), header_version=version),
        )
        server.start()
        opened.append(server)
        return server

    yield open_house
    for server in opened:
        server.stop()


class Device:
    """A xiaozhi device, as small as it can be."""

    def __init__(self, server, *, version=1, mode="auto"):
        self.version, self.mode = version, mode
        with urllib.request.urlopen(_config_request(server), timeout=5) as answer:
            given = json.load(answer)["websocket"]
        self.link = connect(given["url"], compression=None, additional_headers={
            "Authorization": f"Bearer {given['token']}", "Protocol-Version": str(version)}).__enter__()
        self.messages: list = []
        self.audio: list = []
        self.say({"type": "hello", "version": version, "transport": "websocket",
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
        voiced = recording[np.abs(recording) > 500]
        assert 0.9 < len(voiced) / HEARING_RATE < 1.1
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

    @pytest.mark.parametrize("rubbish", ["not json", "[]", '{"type": 3}', '{"no": "type"}'])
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

        def watched(text, language, on_token, wanted):
            answer(text, language, on_token, wanted)
            wanted_after.append(wanted())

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
            SharedEars(types.SimpleNamespace(model=None, _whisper_backend=None),
                       types.SimpleNamespace())(_tone(0.1, HEARING_RATE))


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
        reply = daemon.answer_satellite("Tu te souviens ?", "fr", None, lambda: True)

        ((args, options),) = self.calls
        assert reply == "Oui."
        assert args[2] is None, "the computer must not speak the robot's reply"
        assert args[4] == "the shared conversation"
        assert options["origin"] == SATELLITE_ORIGIN and options["language"] == "fr"

    def test_it_waits_its_turn(self, daemon):
        with daemon.query_lock():
            asking = threading.Thread(
                target=daemon.answer_satellite, args=("Et moi ?", "fr", None, lambda: True))
            asking.start()
            time.sleep(0.1)
            assert self.calls == []
        asking.join(5)
        assert len(self.calls) == 1

    def test_a_question_nobody_waits_on_is_not_run(self, daemon):
        assert daemon.answer_satellite("Allô ?", "fr", None, lambda: False) is None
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

    def test_no_voice_is_an_error_he_is_told_about(self, monkeypatch):
        engine, _ = self._engine(monkeypatch, [])
        monkeypatch.setattr(engine, "_voice_for", lambda language: None)

        with pytest.raises(RuntimeError):
            list(engine.render("Bonjour.", "fr"))
