"""The dictation hotkey answers to his hands, and to its own keys alone.

The engine hears every key of the keyboard, and the paste sends some of its
own: it lets go of the modifiers, then types Ctrl+V. These are not him letting
go of a dictation he still holds, nor pressing for a new one, and what he does
with the hotkey meanwhile still counts (`dictation.spec.md`, "Whose Keys").

The keys go through pynput's real listener, short of its hook, so the engine
is told of them as it is in service. The microphone, Whisper, the clipboard,
the keyboard the paste types on and the system are stand-ins: a paste of these
tests never reaches the developer's own keyboard or clipboard.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from contextlib import nullcontext
from itertools import groupby
from types import SimpleNamespace

import pytest

from jarvis.dictation import dictation_engine as de

from test_every_dictation_told_of_is_told_over import (
    _WAIT, OVER, READS, RECORDS, _Desk, _wait_for,
)

np, keyboard = de.np, de.pynput_keyboard

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(np is None or keyboard is None, reason="no audio or keyboard library"),
]


def _letter(char, code=None):
    return keyboard.KeyCode.from_char(char, vk=code)


def _keys_of(hotkey):
    named = {"ctrl": "ctrl_l", "shift": "shift", "cmd": "cmd", "alt": "alt_l"}
    return [getattr(keyboard.Key, named[part]) if part in named else _letter(part)
            for part in hotkey.split("+")]


class _TypedByThePaste:
    """pynput's ``Controller``: the keys it sends come back to the listener,
    at once or when the test says so."""

    def __init__(self, desk):
        self._desk = desk

    def press(self, key):
        self._desk.paste_sends("on_press", key)

    def release(self, key):
        self._desk.paste_sends("on_release", key)

    def tap(self, key):
        self.press(key)
        self.release(key)


class _Clock:
    """The engine's ``time``. It goes on when the test says so, and its waits
    take none: the paste has one before its keys, for him to let go of his."""

    def __init__(self, while_it_waits):
        self.now = 1_000_000.0
        self._while_it_waits = while_it_waits

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, _seconds):
        self._while_it_waits()


# The keyboards the stand-ins for the systems have: what each key types,
# without Shift and with it. The digits of a French keyboard need Shift, and
# are on the numeric pad too.
_KEYS_OF_WINDOWS = {0x44: "dD", 0x31: "&1", 0x32: "é2", 0xDC: "*µ",
                    0xDE: "iİ"}  # "i" as on a Turkish one
_KEYS_OF_MACOS = {2: "dD", 9: "vV", 18: "&1", 19: "é2", 83: "11", 84: "22"}


def _vk_key_scan(char):
    """Windows's ``VkKeyScanW``: the key, and Shift in the high byte. It knows
    nothing of the numeric pad."""
    for code, types in _KEYS_OF_WINDOWS.items():
        if char.value in types:
            return code | types.index(char.value) << 8
    return -1


def _keyboards(at_start):
    at_start.setattr(ctypes, "windll", SimpleNamespace(
        user32=SimpleNamespace(VkKeyScanW=_vk_key_scan)), raising=False)
    at_start.setitem(sys.modules, "pynput._util.darwin", SimpleNamespace(
        keycode_context=lambda: nullcontext(_KEYS_OF_MACOS),
        keycode_to_string=lambda layout, code, modifier_state=0:
            layout[code][modifier_state == 2] if code in layout else ""))


def _no_keyboard(at_start):
    at_start.setitem(sys.modules, "pynput._util.darwin", None)


def _keyboard_of_this_computer(_at_start):
    pass


class _HotkeyDesk(_Desk):
    """His desk, with the engine started and its paste typing for real."""

    def __init__(self, monkeypatch, hotkey, system="win32", keyboards=_keyboards):
        super().__init__(monkeypatch, hotkey)
        self._keys = _keys_of(hotkey)
        self.whisper.words = "Bonjour à tous."
        self.his_are_sent = False  # his hotkey comes from a program (remote desktop)
        self.told_late = False
        self._to_tell: list = []
        self._marks = system != "linux"  # the keys a program sends, for pynput
        self.senders: list = []
        self.pastes = 0
        self.before_the_keys = self.between_the_keys = None
        self.clock = _Clock(lambda: self._once("before_the_keys"))

        monkeypatch.setattr(de, "time", self.clock)
        monkeypatch.setattr(de, "_paste_keys", de._PasteKeys())  # no other test's paste
        monkeypatch.setattr(de, "sys", SimpleNamespace(platform=system))
        monkeypatch.setattr(de.platform, "system", lambda: {
            "win32": "Windows", "darwin": "Darwin", "linux": "Linux"}[system])
        monkeypatch.setattr(de.platform, "mac_ver", lambda: ("15.0", ("", "", ""), ""))
        for clipboard in ("_clipboard_windows", "_clipboard_macos", "_clipboard_linux"):
            monkeypatch.setattr(de, clipboard, lambda _text: None)
        monkeypatch.setattr(de, "_check_macos_accessibility", lambda: True)
        monkeypatch.setattr(de, "_paste_cgevent", self._paste_as_macos_does)
        monkeypatch.setattr(keyboard, "Controller", lambda: _TypedByThePaste(self))
        monkeypatch.setattr(keyboard.Listener, "start", lambda _listener: None)
        self.engine.set_on_dictation_result(self._pasted)
        with pytest.MonkeyPatch.context() as at_start:
            keyboards(at_start)
            self.engine.start()

    @property
    def listener(self):
        return self.engine._listener

    # The paste

    def _once(self, moment):
        what_he_does = getattr(self, moment)
        setattr(self, moment, None)
        if what_he_does:
            what_he_does()

    def _paste_as_macos_does(self):
        """V alone, which carries Cmd as a flag."""
        _TypedByThePaste(self).tap("v")
        return True

    def paste_sends(self, step, key):
        self.senders.append(threading.get_ident())
        if step == "on_press":
            self._once("between_the_keys")
        # Windows tells which Ctrl it is, though the paste names neither.
        key = keyboard.Key.ctrl_l if key is keyboard.Key.ctrl else key
        self._to_tell.append((step, _letter(key) if isinstance(key, str) else key))
        if not self.told_late:
            self.tell_what_the_paste_sent()

    def tell_what_the_paste_sent(self):
        told, self._to_tell = self._to_tell, []
        for step, key in told:
            getattr(self.listener, step)(key, self._marks)

    def _pasted(self, _entry):
        self.pastes += 1

    def reads_and_pastes(self):
        """Whisper reads the oldest dictation, and its words are pasted."""
        pastes = self.pastes
        self.whisper.let_it_read()
        assert _wait_for(lambda: self.pastes == pastes + 1), "nothing is pasted"

    # His hands

    def presses(self):
        for key in self._keys:
            self.listener.on_press(key, self.his_are_sent)

    def lets_go(self):
        for key in reversed(self._keys):
            self.listener.on_release(key, self.his_are_sent)

    def holds(self):
        self.presses()
        assert _wait_for(lambda: self.engine._stream is not None), "nothing records"


@pytest.fixture
def desk_of(monkeypatch):
    desks = []

    def make(hotkey, **options):
        desks.append(_HotkeyDesk(monkeypatch, hotkey, **options))
        return desks[-1]

    yield make
    # Nothing may be left to paste once the real clipboard and keyboard are
    # back: what is still unread is read as nothing, and what runs ends here.
    for desk in desks:
        desk.whisper.words = ""
        for held_up in (desk.microphone_found, desk.stop_beep_played, desk.may_close):
            held_up.set()
        desk.whisper.let_it_read(10)
        desk.engine.stop()
    for desk in desks:
        desk.settles()


HOTKEYS = pytest.mark.parametrize("hotkey", ["ctrl+cmd", "ctrl+shift+d"])
LATE = pytest.mark.parametrize("late", [
    pytest.param(False, id="told-at-once"), pytest.param(True, id="told-late")])
SYSTEMS = pytest.mark.parametrize("system", ["win32", "darwin", "linux"])


# ── The paste of one dictation, over the next one ──────────────────────


@HOTKEYS
@pytest.mark.parametrize("moment, system", [
    pytest.param("before_the_keys", "win32", id="before-its-keys-on-windows"),
    pytest.param("before_the_keys", "darwin", id="before-its-keys-on-macos"),
    pytest.param("before_the_keys", "linux", id="before-its-keys-on-linux"),
    pytest.param("between_the_keys", "win32", id="between-its-keys-on-windows"),
    pytest.param("between_the_keys", "darwin", id="between-its-keys-on-macos"),
])
def test_a_hotkey_let_go_during_the_paste_ends_the_recording(desk_of, hotkey, moment, system):
    desk = desk_of(hotkey, system=system)
    desk.dictates()
    desk.holds()
    setattr(desk, moment, desk.lets_go)

    desk.reads_and_pastes()

    assert not desk.engine.is_recording, "it records on, though he let go"
    desk.whisper.let_it_read()
    assert desk.settles() == [RECORDS, READS, RECORDS, READS, OVER]
    assert desk.pastes == 2


@pytest.mark.parametrize("hotkey", ["ctrl+cmd", "ctrl+shift+d", "ctrl+v"])
@LATE
@SYSTEMS
def test_the_keys_of_the_paste_do_not_let_go_of_what_he_holds(desk_of, hotkey, late, system):
    """The system tells of a key a moment after the paste has sent it."""
    desk = desk_of(hotkey, system=system)
    desk.told_late = late
    desk.dictates()
    desk.holds()

    desk.reads_and_pastes()
    desk.clock.now += 0.1
    desk.tell_what_the_paste_sent()

    assert desk.engine.is_recording, "the paste let go of the hotkey for him"


@HOTKEYS
def test_he_lets_go_as_usual_once_the_paste_is_over(desk_of, hotkey):
    desk = desk_of(hotkey)
    desk.dictates()
    desk.holds()
    desk.reads_and_pastes()

    desk.lets_go()

    desk.whisper.let_it_read()
    assert desk.settles() == [RECORDS, READS, RECORDS, READS, OVER]


@HOTKEYS
def test_where_keys_look_alike_he_is_heard_again_after_the_paste(desk_of, hotkey):
    desk = desk_of(hotkey, system="linux")
    desk.dictates()
    desk.holds()
    desk.reads_and_pastes()
    desk.clock.now += 0.2

    desk.lets_go()

    assert not desk.engine.is_recording


def test_two_pastes_do_not_mix_their_keys(desk_of):
    """The keys of one are over while the other still sends its own."""
    desk = desk_of("ctrl+cmd", system="linux")
    another = threading.Thread(target=de._clipboard_paste, args=("À demain.",))

    def pastes_another():
        another.start()
        another.join(0.1)

    desk.between_the_keys = pastes_another
    de._clipboard_paste("Bonjour à tous.")
    another.join(_WAIT)

    assert [who for who, _ in groupby(desk.senders)] == [threading.get_ident(), another.ident]


@HOTKEYS
def test_a_hotkey_pressed_during_the_paste_starts_a_dictation(desk_of, hotkey):
    desk = desk_of(hotkey)
    desk.between_the_keys = desk.presses
    desk.dictates()

    desk.reads_and_pastes()

    assert _wait_for(lambda: desk.engine._stream is not None), "his press was not heard"
    desk.whisper.let_it_read()
    desk.lets_go()
    assert desk.settles().count(RECORDS) == 2 and desk.told[-1] == OVER


@pytest.mark.parametrize("hotkey", ["ctrl", "ctrl+v"])
@LATE
@SYSTEMS
def test_the_keys_of_the_paste_start_no_dictation(desk_of, hotkey, late, system):
    """Ctrl+V is what the paste types, and Ctrl a part of it."""
    desk = desk_of(hotkey, system=system)
    desk.told_late = late
    desk.dictates()

    desk.reads_and_pastes()
    desk.clock.now += 0.1
    desk.tell_what_the_paste_sent()

    assert desk.settles() == [RECORDS, READS, OVER]


def test_the_keys_of_a_paste_that_outlasts_its_engine_start_no_dictation(desk_of, monkeypatch):
    """Dictation is started again while the last words are being pasted."""
    last, new = desk_of("ctrl"), desk_of("ctrl")
    last.dictates()
    last.engine.stop()
    # The keyboard is one: what the last engine's paste sends, the new one hears.
    monkeypatch.setattr(keyboard, "Controller", lambda: _TypedByThePaste(new))

    last.reads_and_pastes()

    assert new.settles() == []


@HOTKEYS
def test_a_hotkey_sent_by_another_program_dictates(desk_of, hotkey):
    """A remote desktop, a remapped key, an on-screen keyboard: the system
    tells their keys as it does the paste's."""
    desk = desk_of(hotkey)
    desk.his_are_sent = True
    desk.whisper.let_it_read()

    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER]


def _windows_tells(desk, message, code, scan_code, flags=0):
    """Through pynput's own hook, of which this is the message."""
    key = desk.listener._KBDLLHOOKSTRUCT(vkCode=code, scanCode=scan_code, flags=flags)
    told = desk.listener._convert(0, message, ctypes.addressof(key))
    if told is not None:
        desk.listener._process(*told)


_KEY_DOWN, _KEY_UP, _LEFT_CTRL, _LEFT_SHIFT = 0x0100, 0x0101, 0xA2, 0xA0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows tells its keys its own way")
@pytest.mark.parametrize("scan_code, flags, his", [
    pytest.param(0x1D, 0x00, True, id="his"),
    pytest.param(0x1D, 0x10, False, id="sent-by-the-paste"),
    pytest.param(0x21D, 0x00, False, id="added-to-the-altgr-the-paste-lets-go-of"),
])
def test_a_ctrl_let_go_during_the_paste_as_windows_tells_it(desk_of, scan_code, flags, his):
    """On a layout that has AltGr, Windows adds a left Ctrl to it, and may not
    mark it as sent even when the AltGr is."""
    desk = desk_of("ctrl+cmd")
    desk.dictates()
    desk.holds()
    desk.between_the_keys = lambda: _windows_tells(
        desk, _KEY_UP, _LEFT_CTRL, scan_code, flags)

    desk.reads_and_pastes()

    assert desk.engine.is_recording is not his


# ── The keys of the hotkey, and no other ───────────────────────────────

# What pynput tells of a key while the hotkey's modifiers are held.
_AS_TOLD = [
    pytest.param("win32", "ctrl+shift+d", ("\x04", 0x44), ("\x16", 0x56), id="windows"),
    pytest.param("win32", "ctrl+shift+1", (None, 0x31), (None, 0x32), id="windows-digit"),
    pytest.param("win32", "ctrl+alt+1", ("1", 0x61), ("2", 0x62), id="windows-numeric-pad"),
    pytest.param("win32", "ctrl+*", (None, 0xDC), (None, 0xBA), id="windows-sign"),
    pytest.param("win32", "ctrl+*", ("*", 0x6A), ("-", 0x6D), id="windows-numeric-pad-sign"),
    pytest.param("win32", "ctrl+shift+i", (None, 0xDE), ("\t", 0x49), id="windows-turkish"),
    pytest.param("win32", "ctrl+shift+f", ("\x06", 0x46), ("\x16", 0x56), id="windows-no-such-letter"),
    pytest.param("darwin", "ctrl+shift+d", ("d", 2), ("v", 9), id="macos"),
    pytest.param("darwin", "cmd+alt+d", ("∂", 2), ("√", 9), id="macos-option"),
    pytest.param("darwin", "ctrl+shift+1", ("1", 18), ("2", 19), id="macos-digit"),
    pytest.param("darwin", "cmd+alt+1", ("1", 83), ("2", 84), id="macos-numeric-pad"),
    pytest.param("linux", "ctrl+shift+d", ("D", 0x44), ("V", 0x56), id="x11"),
    pytest.param("linux", "ctrl+alt+d", ("d", 0x64), ("v", 0x76), id="x11-alt"),
]


def _told(char_and_code):
    char, code = char_and_code
    return keyboard.KeyCode(vk=code, char=char)


@pytest.mark.parametrize("system, hotkey, its_key, another", _AS_TOLD)
def test_the_letter_of_the_hotkey_dictates(
        desk_of, system, hotkey, its_key, another):
    desk = desk_of(hotkey, system=system)
    desk._keys[-1] = _told(its_key)
    desk.whisper.let_it_read()

    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER]


@pytest.mark.parametrize("system, hotkey, its_key, another", _AS_TOLD)
def test_another_letter_with_the_same_modifiers_dictates_nothing(
        desk_of, system, hotkey, its_key, another):
    """Ctrl+Shift+V pastes as plain text in many programs."""
    desk = desk_of(hotkey, system=system)
    desk._keys[-1] = _told(another)

    desk.presses()
    assert not desk.engine.is_recording
    desk.lets_go()

    assert desk.settles() == []


@pytest.mark.parametrize("system, hotkey, its_key, another", _AS_TOLD)
def test_another_letter_let_go_leaves_the_dictation_going(
        desk_of, system, hotkey, its_key, another):
    desk = desk_of(hotkey, system=system)
    desk._keys[-1] = _told(its_key)
    desk.holds()

    desk.listener.on_press(_told(another), False)
    desk.listener.on_release(_told(another), False)

    assert desk.engine.is_recording


def test_a_key_the_system_cannot_name_dictates_nothing(desk_of):
    desk = desk_of("ctrl+shift+d")
    desk._keys[-1] = None

    desk.presses()
    desk.lets_go()

    assert desk.settles() == []


def test_a_keyboard_that_cannot_be_read_leaves_the_hotkey_its_letter(desk_of):
    """The layout is not to be had: the character alone tells the key."""
    desk = desk_of("ctrl+shift+d", system="darwin", keyboards=_no_keyboard)
    desk._keys[-1] = _told(("v", 9))
    desk.presses()
    desk.lets_go()
    desk._keys[-1] = _told(("d", 2))
    desk.whisper.let_it_read()

    desk.dictates()

    assert desk.settles() == [RECORDS, READS, OVER]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows tells its keys its own way")
@pytest.mark.parametrize("sign", ["d", "v", "1", ","])
def test_the_hotkey_as_windows_tells_it(desk_of, sign):
    """Through pynput's own reading of the messages of Windows, on the layout
    of this computer: the key that types *sign*, with Ctrl and Shift held."""
    code = ctypes.windll.user32.VkKeyScanW(ctypes.c_wchar(sign)) & 0xFF
    for hotkey, dictates in ((f"ctrl+shift+{sign}", True), ("ctrl+shift+x", False)):
        desk = desk_of(hotkey, keyboards=_keyboard_of_this_computer)
        desk.listener._translator._modifier_state = lambda: (True, True, False)
        for key in (_LEFT_CTRL, _LEFT_SHIFT, code):
            desk.listener._process(_KEY_DOWN, key)
        assert desk.engine.is_recording is dictates, hotkey
        for key in (code, _LEFT_SHIFT, _LEFT_CTRL):
            desk.listener._process(_KEY_UP, key)
        assert not desk.engine.is_recording


# ── A press is timed from itself ───────────────────────────────────────


@HOTKEYS
def test_a_press_outlives_the_recording_the_ceiling_stopped(desk_of, hotkey):
    """Its microphone hears one last block as it closes: that one's ten
    minutes are not the new press's."""
    desk = desk_of(hotkey)
    desk.may_close.clear()
    desk.holds()
    last = desk.engine._stream
    desk.clock.now += de._MAX_RECORDING_SECONDS + 1
    last.hears()
    assert desk.closing.wait(_WAIT) and not desk.engine.is_recording, "no ceiling"
    desk.lets_go()

    desk.presses()
    last.hears()

    assert desk.engine.is_recording, "the new press was stopped by the last recording"
    desk.may_close.set()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.whisper.let_it_read(2)
    desk.lets_go()
    assert desk.settles().count(RECORDS) == 2 and desk.told[-1] == OVER


@HOTKEYS
def test_a_double_tap_is_one_though_the_microphone_is_slow_to_find(desk_of, hotkey):
    desk = desk_of(hotkey)
    desk.engine._double_tap_window = _WAIT
    desk.microphone_found.clear()

    for _ in range(2):
        desk.presses()
        desk.lets_go()
    assert desk.engine.is_recording, "his two taps were taken for two dictations"

    desk.microphone_found.set()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.whisper.let_it_read()
    desk.listener.on_press(keyboard.Key.esc, False)
    assert desk.settles() == [RECORDS, READS, OVER]


@HOTKEYS
def test_a_key_held_while_the_microphone_is_looked_for_is_no_tap(desk_of, hotkey):
    """He held it a second, though the recording has only just begun."""
    desk = desk_of(hotkey)
    desk.engine._double_tap_window = 0.4
    desk.microphone_found.clear()
    desk.presses()
    desk.clock.now += 1.0
    desk.microphone_found.set()
    assert _wait_for(lambda: desk.engine._stream is not None)
    desk.lets_go()

    desk.holds()
    desk.lets_go()

    assert not desk.engine.is_recording, "a hold and a tap were taken for two taps"
