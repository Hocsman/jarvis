"""What the dictation engine tells of a dictation, however the presses fall.

The listener pauses when it is told that he dictates and hears again when it
is told that it is over (`dictation.spec.md`, "What the Listener Is Told"). A
dictation told of and never told over leaves her deaf, to her name included.

He can press the key again while the words of the last dictation are still
being read: the press may be refused, end at once, or record. These tests
press and release the real hotkey, over a stand-in for the microphone and for
Whisper, which reads when the test lets it.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import pytest

import thread_guard

from jarvis.dictation import dictation_engine as de

np, keyboard = de.np, de.pynput_keyboard

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(np is None or keyboard is None, reason="no audio or keyboard library"),
]

RECORDS, READS, OVER = "he records", "his words are read", "it is over"

_WAIT = 5.0
_MICROPHONE = {"name": "Microphone (MSI GV60)", "max_input_channels": 1,
               "default_samplerate": 16000.0}
_ANOTHER = {"name": "Built-in Microphone", "max_input_channels": 1,
            "default_samplerate": 16000.0}


def _wait_for(condition) -> bool:
    deadline = time.monotonic() + _WAIT
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return bool(condition())


class _Whisper:
    """Hears nothing in what he said, one reading for each `let_it_read`."""

    def __init__(self):
        self._turns = threading.Semaphore(0)
        self.readings = 0

    def let_it_read(self, times: int = 1) -> None:
        self._turns.release(times)

    def transcribe(self, _audio, **_options):
        self.readings += 1
        self._turns.acquire(timeout=_WAIT)
        return [], None


class _Desk:
    """The engine, his hands on the keyboard, his microphone and Whisper."""

    def __init__(self, monkeypatch):
        self.told: list = []
        self.whisper = _Whisper()
        self.whisper_loaded = True
        self.inputs = [_MICROPHONE, _ANOTHER]  # or the error reading them raises
        self.opens = True
        self.seconds_said = 0.5
        self.microphone_found = threading.Event()
        self.microphone_found.set()
        self.stop_beep_played = threading.Event()
        self.stop_beep_played.set()

        sound = MagicMock()
        sound.query_devices.side_effect = self._query_devices
        sound.InputStream.side_effect = self._open
        monkeypatch.setattr(de, "sd", sound)
        monkeypatch.setattr(de, "_play_beep", self._beep)
        self.engine = de.DictationEngine(
            whisper_model_ref=lambda: self.whisper if self.whisper_loaded else None,
            whisper_backend_ref=lambda: "faster-whisper",
            mlx_repo_ref=lambda: None,
            hotkey="ctrl+shift+d",
            voice_device="MSI GV60",
            on_dictation_start=lambda: self.told.append(RECORDS),
            on_dictation_processing_start=lambda: self.told.append(READS),
            on_dictation_end=lambda: self.told.append(OVER),
        )
        # How soon a second tap makes a double tap. The tests press faster
        # than he does: at zero, each press is a dictation of its own.
        self.engine._double_tap_window = 0.0
        self._before = thread_guard.snapshot()

    def _query_devices(self, device=None, kind=None):
        self.microphone_found.wait(_WAIT)
        if isinstance(self.inputs, Exception):
            raise self.inputs
        return self.inputs if device is None and kind is None else self.inputs[device or 0]

    def _open(self, callback=None, samplerate=16000, **_kwargs):
        if not self.opens:
            raise OSError("Error opening InputStream: Device unavailable [PaErrorCode -9985]")
        said = np.zeros((int(self.seconds_said * samplerate), 1), dtype=np.float32)
        stream = MagicMock()
        stream.start.side_effect = lambda: callback(said, len(said), None, None)
        return stream

    def _beep(self, wav):
        if wav == de._get_stop_beep():
            self.stop_beep_played.wait(_WAIT)

    # What he does

    def presses(self) -> None:
        for key in (keyboard.Key.ctrl_l, keyboard.Key.shift, keyboard.KeyCode.from_char("d")):
            self.engine._on_key_press(key)

    def lets_go(self) -> None:
        for key in (keyboard.KeyCode.from_char("d"), keyboard.Key.shift, keyboard.Key.ctrl_l):
            self.engine._on_key_release(key)

    def dictates(self) -> None:
        """He holds the key, says something and lets go: Whisper has it."""
        readings = self.whisper.readings
        self.presses()
        assert _wait_for(lambda: self.engine._stream is not None), "nothing records"
        self.lets_go()
        assert _wait_for(lambda: self.whisper.readings == readings + 1), "nothing is read"

    # What comes of it

    def settles(self) -> list:
        """Everything told once nothing the engine started runs any more."""
        thread_guard.wait_for_workers(self._before, timeout=_WAIT)
        return self.told


@pytest.fixture
def desk(monkeypatch):
    desk = _Desk(monkeypatch)
    yield desk
    for held_up in (desk.microphone_found, desk.stop_beep_played):
        held_up.set()
    desk.whisper.let_it_read(10)
    desk.engine.stop()


def _unplugged(desk):
    desk.inputs = [_ANOTHER]


def _list_unreadable(desk):
    desk.inputs = OSError("Error querying device -1")


def _whisper_gone(desk):
    desk.whisper_loaded = False


def test_a_dictation_is_told_of_step_by_step(desk):
    desk.whisper.let_it_read()

    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER]


# ── He presses again while his words are read ──────────────────────────


@pytest.mark.parametrize("refusal", [
    pytest.param(_unplugged, id="microphone-unplugged"),
    pytest.param(_list_unreadable, id="device-list-unreadable"),
    pytest.param(_whisper_gone, id="whisper-gone"),
])
def test_a_press_refused_meanwhile_leaves_the_dictation_its_end(desk, refusal):
    desk.dictates()
    refusal(desk)

    desk.presses()
    assert _wait_for(lambda: not desk.engine.is_recording), "the press was not refused"
    desk.lets_go()
    assert desk.told == [RECORDS, READS]

    desk.whisper.let_it_read()
    assert desk.settles() == [RECORDS, READS, OVER]


def test_a_press_accepted_meanwhile_puts_the_end_off_to_its_own(desk):
    desk.dictates()
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)

    desk.whisper.let_it_read()
    assert desk.settles() == [RECORDS, READS, RECORDS], "she hears again while he dictates"

    desk.whisper.let_it_read()
    desk.lets_go()
    assert desk.settles() == [RECORDS, READS, RECORDS, READS, OVER]


def _its_microphone_does_not_open(desk):
    desk.opens = False
    desk.presses()


def _it_is_too_short_to_be_read(desk):
    desk.seconds_said = 0.1
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()


@pytest.mark.parametrize("ends_at_once", [
    pytest.param(_its_microphone_does_not_open, id="its-microphone-does-not-open"),
    pytest.param(_it_is_too_short_to_be_read, id="it-is-too-short-to-be-read"),
])
def test_a_second_dictation_over_first_leaves_the_first_being_read(desk, ends_at_once):
    """It is shown as read again, and is over once it has been."""
    desk.dictates()

    ends_at_once(desk)
    assert _wait_for(lambda: desk.told == [RECORDS, READS, RECORDS, READS]), desk.told
    time.sleep(0.1)
    assert OVER not in desk.told, "she hears again while his words are read"

    desk.whisper.let_it_read()
    assert desk.settles() == [RECORDS, READS, RECORDS, READS, OVER]


def test_the_engine_stopped_over_both_tells_one_end(desk):
    desk.dictates()
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)

    desk.engine.stop()
    desk.whisper.let_it_read()

    told = desk.settles()
    assert told.count(OVER) == 1 and told[-1] == OVER, told


# ── He lets go at once ─────────────────────────────────────────────────


def test_a_key_let_go_before_the_microphone_is_found_tells_nothing(desk):
    """No recording was told of: there is nothing to read, and no end."""
    desk.microphone_found.clear()
    desk.presses()
    desk.lets_go()
    time.sleep(0.1)
    desk.microphone_found.set()

    assert desk.settles() == []


def test_a_key_let_go_as_the_recording_is_told_of_is_over_after_it(desk):
    """The listener takes a moment to pause: its end does not overtake it."""
    pausing = threading.Event()

    def pauses():
        pausing.set()
        time.sleep(0.2)
        desk.told.append(RECORDS)

    desk.engine._on_dictation_start = pauses
    desk.presses()
    assert pausing.wait(_WAIT)

    desk.lets_go()

    assert desk.settles() == [RECORDS, READS, OVER]


def test_a_press_refused_once_let_go_leaves_the_next_one_recording(desk):
    asked, answered, presses = threading.Event(), threading.Event(), []

    def whisper():
        presses.append(None)
        if len(presses) > 1:
            return desk.whisper
        asked.set()
        answered.wait(_WAIT)
        return None

    desk.engine._whisper_model_ref = whisper
    desk.presses()
    assert asked.wait(_WAIT)
    desk.lets_go()
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)

    answered.set()

    assert desk.settles() == [RECORDS]
    assert desk.engine.is_recording


def test_a_double_tap_shows_that_he_records_until_he_stops(desk):
    """The first tap's recording closes once the second has begun."""
    desk.engine._double_tap_window = _WAIT
    desk.stop_beep_played.clear()
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()

    desk.whisper.let_it_read(2)
    desk.stop_beep_played.set()
    assert desk.settles() == [RECORDS, RECORDS], "his hands are free and he still records"

    desk.engine._on_key_press(keyboard.Key.esc)
    assert desk.settles() == [RECORDS, RECORDS, READS, OVER]


def test_a_double_tap_refused_leaves_the_next_key_he_holds_his_to_let_go(desk):
    """Hands-free ends with the press it was for."""
    desk.engine._double_tap_window = _WAIT
    desk.whisper.let_it_read(2)
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()
    assert desk.settles() == [RECORDS, READS, OVER]
    _unplugged(desk)
    desk.microphone_found.clear()
    desk.presses()
    desk.lets_go()
    assert desk.engine.is_recording, "the double tap was not taken for one"
    desk.microphone_found.set()
    assert _wait_for(lambda: not desk.engine.is_recording), "the press was not refused"

    desk.inputs = [_MICROPHONE]
    desk.engine._double_tap_window = 0.0
    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER] * 2


# ── Something fails on the way ─────────────────────────────────────────


@pytest.mark.parametrize("step", [
    "_on_dictation_start", "_on_dictation_processing_start", "_on_dictation_end"])
def test_a_listener_that_fails_at_a_step_is_told_the_others(desk, step):
    tells = getattr(desk.engine, step)

    def fails():
        tells()
        raise RuntimeError("the listener is gone")

    setattr(desk.engine, step, fails)
    desk.whisper.let_it_read()

    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER]


def test_a_stop_beep_that_fails_does_not_keep_her_deaf(desk, monkeypatch):
    def beep(wav):
        if wav == de._get_stop_beep():
            raise RuntimeError("beep broken")

    monkeypatch.setattr(de, "_play_beep", beep)
    desk.presses()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()

    assert desk.settles() == [RECORDS, OVER]
