"""
Dictation Engine — hold a hotkey to record speech, release to paste transcription.

Completely independent from the assistant pipeline (no wake words, intent judge,
profiles, or TTS). Uses a shared Whisper model reference to avoid double memory.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import platform
import struct
import sys
import threading
import time
from typing import Any, Callable, Optional

from ..debug import debug_log
from ..listening.whisper_vad import transcribe as transcribe_faster_whisper
from ..utils.audio_lock import portaudio_lock
from ..utils.audio_stream import (
    DeviceListUnavailable,
    IndexNamesNoInput,
    InputDeviceNotFound,
    open_input_stream,
    refresh_input_devices,
    resolve_input_device,
)
from .history import DictationHistory

_MAX_RECORDING_SECONDS = 600.0  # 10 minutes max safety ceiling

# Optional imports — graceful degradation when dependencies are missing.
# sounddevice raises OSError (not ImportError) when the PortAudio shared
# library itself is missing, so both must be treated as "no audio".
try:
    import sounddevice as sd
    import numpy as np
except (ImportError, OSError) as _audio_import_error:
    sd = None
    np = None
    debug_log(f"audio backend unavailable, dictation disabled: {_audio_import_error!r}", "dictation")

# pynput can fail with non-ImportError exceptions too (e.g. no X display
# on headless Linux), and a broken hotkey backend must not crash the app.
try:
    from pynput import keyboard as pynput_keyboard
except Exception as _pynput_import_error:
    pynput_keyboard = None
    debug_log(f"pynput unavailable, dictation hotkey disabled: {_pynput_import_error!r}", "dictation")


# ---------------------------------------------------------------------------
# Beep generation
# ---------------------------------------------------------------------------

def _generate_beep_wav(freq: float = 520, duration: float = 0.10) -> bytes:
    """Generate a short beep as in-memory WAV bytes."""
    sample_rate = 44100
    num_samples = int(sample_rate * duration)
    samples: list[int] = []

    for i in range(num_samples):
        t = i / sample_rate
        attack = 1 - math.exp(-t * 800)
        decay = math.exp(-t * 30)
        envelope = attack * decay
        sample = envelope * math.sin(2 * math.pi * freq * t)
        sample_int = int(sample * 32767 * 0.6)
        samples.append(max(-32768, min(32767, sample_int)))

    buf = io.BytesIO()
    num_channels = 1
    bits = 16
    byte_rate = sample_rate * num_channels * bits // 8
    block_align = num_channels * bits // 8
    data_size = num_samples * block_align

    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<H", 1))
    buf.write(struct.pack("<H", num_channels))
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", byte_rate))
    buf.write(struct.pack("<H", block_align))
    buf.write(struct.pack("<H", bits))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    for s in samples:
        buf.write(struct.pack("<h", s))

    return buf.getvalue()


_START_BEEP: Optional[bytes] = None
_STOP_BEEP: Optional[bytes] = None


def _get_start_beep() -> bytes:
    global _START_BEEP
    if _START_BEEP is None:
        _START_BEEP = _generate_beep_wav(freq=700, duration=0.08)
    return _START_BEEP


def _get_stop_beep() -> bytes:
    global _STOP_BEEP
    if _STOP_BEEP is None:
        _STOP_BEEP = _generate_beep_wav(freq=440, duration=0.10)
    return _STOP_BEEP


def _play_beep(wav_data: bytes) -> None:
    """Play a beep non-blockingly on the current platform."""
    system = platform.system().lower()
    try:
        if system == "windows":
            import winsound
            winsound.PlaySound(wav_data, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        elif sd is not None and np is not None:
            # Cross-platform fallback via sounddevice
            _play_beep_sd(wav_data)
    except Exception as exc:
        debug_log(f"beep playback failed: {exc}", "dictation")


def _play_beep_sd(wav_data: bytes) -> None:
    """Play WAV bytes via sounddevice (blocking but short)."""
    # Parse minimal WAV to extract PCM data
    # Skip to 'data' chunk
    idx = wav_data.find(b"data")
    if idx < 0:
        return
    data_start = idx + 8  # skip 'data' + size u32
    pcm = wav_data[data_start:]
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    # sd.play opens and closes a stream internally: lifecycle work that
    # must be serialised with every other PortAudio user (see audio_lock).
    with portaudio_lock:
        with _suppress_stderr():
            sd.play(samples, samplerate=44100, blocking=True)


# ---------------------------------------------------------------------------
# Clipboard / paste helpers
# ---------------------------------------------------------------------------

# Where pynput marks the keys a program sends (``injected``): Windows and
# macOS tell them from the keyboard's. X11 does not, nor does pynput's uinput
# backend.
_SYSTEMS_MARKING_SENT_KEYS = ("win32", "darwin")

# In the scan code of a key Windows adds to the one sent or pressed: the left
# Ctrl that comes with AltGr, on the layouts that have one.
_ADDED_BY_WINDOWS = 0x200

# How long after the paste has sent its last key the hotkey listener may still
# be told of one, in seconds: it hears them on a thread of its own.
_PASTE_KEYS_LATE = 0.2


class _PasteKeys:
    """Tells the keys the paste sends from his own.

    The hotkey listener hears them all. There is one keyboard, so there is one
    of these for the process: a paste may outlast the engine that began it,
    and the next engine hears its keys too.
    """

    def __init__(self) -> None:
        self._one_paste = threading.Lock()
        self._sending_until = 0.0  # time.monotonic()

    @contextlib.contextmanager
    def being_sent(self):
        """Held over the sending of the keys, and of nothing else."""
        with self._one_paste:
            self._sending_until = math.inf
            try:
                yield
            finally:
                self._sending_until = time.monotonic() + _PASTE_KEYS_LATE

    def include(self, injected: bool) -> bool:
        """Whether a key the listener is told of now is left out as the
        paste's. Where the keys sent are not marked, his own are too while it
        sends them."""
        if time.monotonic() >= self._sending_until:
            return False
        return bool(injected) or sys.platform not in _SYSTEMS_MARKING_SENT_KEYS


_paste_keys = _PasteKeys()


def _clipboard_paste(text: str) -> None:
    """Copy *text* to clipboard and simulate Ctrl+V (Cmd+V on macOS)."""
    if not text:
        return

    system = platform.system().lower()

    # --- put text on clipboard ---
    try:
        if system == "windows":
            _clipboard_windows(text)
        elif system == "darwin":
            _clipboard_macos(text)
        else:
            _clipboard_linux(text)
        debug_log(f"clipboard set ({len(text)} chars)", "dictation")
    except Exception as exc:
        debug_log(f"clipboard write failed: {exc}", "dictation")
        return

    # --- simulate paste keystroke ---
    # Delay to ensure all hotkey modifiers are fully released before pasting.
    time.sleep(0.2)

    if system == "darwin":
        global _accessibility_warned
        if not _accessibility_warned and not _check_macos_accessibility():
            _accessibility_warned = True
            debug_log(
                "Accessibility permission required for paste — "
                "opened System Settings. Grant permission and restart Jarvis.",
                "dictation",
            )
            return

    with _paste_keys.being_sent():
        _send_paste_keys(system)


def _send_paste_keys(system: str) -> None:
    """Type Ctrl+V (Cmd+V on macOS)."""
    # On macOS, use CGEvent API directly — avoids pynput modifier state
    # conflicts and doesn't need separate osascript permissions.
    if system == "darwin":
        if _paste_cgevent():
            debug_log("paste sent via CGEvent", "dictation")
            return
        debug_log("CGEvent paste failed, falling back to pynput", "dictation")

    if pynput_keyboard is None:
        debug_log("pynput unavailable — cannot simulate paste", "dictation")
        return

    ctrl = pynput_keyboard.Controller()
    mod = pynput_keyboard.Key.cmd if system == "darwin" else pynput_keyboard.Key.ctrl

    # Explicitly release common modifiers so the OS doesn't see e.g.
    # Ctrl+Alt+Cmd+V instead of just Cmd+V.
    try:
        for release_key in (
            pynput_keyboard.Key.ctrl_l,
            pynput_keyboard.Key.ctrl_r,
            pynput_keyboard.Key.alt_l,
            pynput_keyboard.Key.alt_r,
            pynput_keyboard.Key.shift_l,
            pynput_keyboard.Key.shift_r,
            pynput_keyboard.Key.cmd,
            pynput_keyboard.Key.cmd_r,
        ):
            try:
                ctrl.release(release_key)
            except Exception:
                pass
    except Exception:
        pass

    time.sleep(0.05)
    try:
        ctrl.press(mod)
        ctrl.tap("v")
        ctrl.release(mod)
        debug_log("paste keystroke sent via pynput", "dictation")
    except Exception as exc:
        debug_log(f"paste keystroke failed: {exc}", "dictation")


def _clipboard_windows(text: str) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    # Set proper return/argument types so handles aren't truncated on 64-bit.
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HANDLE]
    kernel32.GlobalFree.restype = wintypes.HANDLE

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    if not user32.OpenClipboard(None):
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        encoded = text.encode("utf-16-le") + b"\x00\x00"
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not h:
            raise OSError("GlobalAlloc failed")
        ptr = kernel32.GlobalLock(h)
        if not ptr:
            kernel32.GlobalFree(h)
            raise OSError("GlobalLock failed")
        ctypes.memmove(ptr, encoded, len(encoded))
        kernel32.GlobalUnlock(h)
        if not user32.SetClipboardData(CF_UNICODETEXT, h):
            kernel32.GlobalFree(h)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def _clipboard_macos(text: str) -> None:
    import subprocess
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)


def _check_macos_accessibility() -> bool:
    """Check if the process has macOS Accessibility permission.

    Returns True if granted, False if not. On first denial, opens
    System Settings to the Accessibility pane so the user can grant it.
    """
    try:
        import ctypes
        ats = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        # AXIsProcessTrusted() -> Boolean
        ats.AXIsProcessTrusted.restype = ctypes.c_bool
        trusted = ats.AXIsProcessTrusted()
        if not trusted:
            debug_log("Accessibility permission not granted — opening System Settings", "dictation")
            import subprocess
            subprocess.Popen([
                "open",
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            ])
        return trusted
    except Exception as exc:
        debug_log(f"Accessibility check failed: {exc}", "dictation")
        return True  # Assume granted if check fails


# Track whether we've already warned about Accessibility
_accessibility_warned = False


def _paste_cgevent() -> bool:
    """Use macOS CGEvent API to send Cmd+V — avoids pynput modifier conflicts."""
    try:
        import ctypes

        # Load frameworks by absolute path (find_library can miss them)
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )

        # CGEventCreateKeyboardEvent(source, virtualKey, keyDown) -> CGEventRef
        cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
        cg.CGEventCreateKeyboardEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool,
        ]
        # CGEventSetFlags(event, flags)
        cg.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        # CGEventPost(tap, event)
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        # CFRelease(cf) — lives in CoreFoundation
        cf.CFRelease.argtypes = [ctypes.c_void_p]

        kCGHIDEventTap = 0
        kVK_V = 9  # macOS virtual keycode for 'v'
        kCGEventFlagMaskCommand = 0x100000

        # Key down with Cmd
        event_down = cg.CGEventCreateKeyboardEvent(None, kVK_V, True)
        if not event_down:
            debug_log("CGEvent: failed to create key-down event", "dictation")
            return False
        cg.CGEventSetFlags(event_down, kCGEventFlagMaskCommand)
        cg.CGEventPost(kCGHIDEventTap, event_down)
        cf.CFRelease(event_down)

        time.sleep(0.01)

        # Key up with Cmd
        event_up = cg.CGEventCreateKeyboardEvent(None, kVK_V, False)
        if not event_up:
            debug_log("CGEvent: failed to create key-up event", "dictation")
            return False
        cg.CGEventSetFlags(event_up, kCGEventFlagMaskCommand)
        cg.CGEventPost(kCGHIDEventTap, event_up)
        cf.CFRelease(event_up)

        return True
    except Exception as exc:
        debug_log(f"CGEvent paste failed: {exc}", "dictation")
        return False


def _clipboard_linux(text: str) -> None:
    import shutil
    import subprocess
    for cmd in ("xclip", "xsel", "wl-copy"):
        path = shutil.which(cmd)
        if path:
            args = [path]
            if cmd == "xclip":
                args += ["-selection", "clipboard"]
            elif cmd == "xsel":
                args += ["--clipboard", "--input"]
            subprocess.run(args, input=text.encode("utf-8"), check=True)
            return
    debug_log("no clipboard tool found (xclip/xsel/wl-copy)", "dictation")


# ---------------------------------------------------------------------------
# C-level stderr suppression (for PortAudio warnings)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _suppress_stderr():
    """Temporarily redirect C-level stderr to /dev/null.

    PortAudio logs warnings like ``||PaMacCore (AUHAL)|| Error on line …``
    directly to file descriptor 2. Python's contextlib.redirect_stderr only
    catches Python-level writes, so we dup the real fd instead.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


# ---------------------------------------------------------------------------
# Audio resampling
# ---------------------------------------------------------------------------

def _resample(audio, from_rate: int, to_rate: int):
    """Resample a 1-D float32 numpy array from *from_rate* to *to_rate*."""
    if from_rate == to_rate or np is None:
        return audio
    duration = len(audio) / from_rate
    target_len = round(duration * to_rate)
    # Linear interpolation — good enough for speech fed to Whisper
    indices = np.linspace(0, len(audio) - 1, target_len)
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


# ---------------------------------------------------------------------------
# Custom dictionary & LLM post-processing
# ---------------------------------------------------------------------------

def _apply_custom_dictionary(text: str, dictionary: list) -> str:
    """Apply custom dictionary corrections to transcribed text.

    Each entry in *dictionary* is a string. The dictionary is used to fix
    common mis-transcriptions (e.g. "Jarvice" → "Jarvis") by doing
    case-insensitive replacement.  Entries can be ``"wrong -> right"`` pairs
    or single terms that Whisper should have produced verbatim.
    """
    for entry in dictionary:
        if not isinstance(entry, str):
            continue
        if " -> " in entry:
            wrong, _, right = entry.partition(" -> ")
            wrong, right = wrong.strip(), right.strip()
            if wrong and right:
                # Case-insensitive whole-word replacement
                import re
                text = re.sub(
                    r"(?i)\b" + re.escape(wrong) + r"\b",
                    right,
                    text,
                )
    return text


def _llm_clean_dictation(text: str, cfg, *, model: str = "gemma4:e2b", thinking: bool = False) -> str:
    """Use the configured chat backend to remove filler words and tidy
    dictation output. Falls back to the original text if the LLM is
    unreachable, slow, or returns nothing usable."""
    if cfg is None:
        return text

    from ..llm import get_llm_backend
    from ..llm.factory import _SurLaMachine

    system_prompt = (
        "Clean dictated text by removing filler words, hesitations, and false "
        "starts. Keep the meaning and language identical. Return ONLY the "
        "cleaned text, nothing else."
    )
    try:
        # On the machine, always. The four contexts that read his own
        # sentences honour a pin and otherwise follow the model they
        # resolved; this one does not get that choice, because it is not
        # one sentence he addressed to her. It is everything he dictates, all day,
        # into applications that have nothing to do with the assistant.
        #
        # Nothing local answering costs the cleanup and nothing else:
        # the fallback below returns the words he actually said, which
        # is what every other failure here already does.
        cleaned = get_llm_backend(_SurLaMachine(cfg)).direct(
            model, system_prompt, text,
            timeout_sec=5.0,
            thinking=thinking,
        )
        if cleaned and cleaned.strip():
            cleaned = cleaned.strip()
            debug_log(f"LLM filler removal: {text!r} → {cleaned!r}", "dictation")
            return cleaned
    except Exception as exc:
        debug_log(f"LLM filler removal failed (using raw text): {exc}", "dictation")
    return text


# ---------------------------------------------------------------------------
# Hotkey string parsing
# ---------------------------------------------------------------------------

_MODIFIER_MAP = {
    "ctrl": "ctrl_l",
    "shift": "shift_l",
    "alt": "alt_l",
    "cmd": "cmd",
    "super": "cmd",
    "win": "cmd",
}


def parse_hotkey(combo: str):
    """Parse a hotkey string like ``'ctrl+shift+d'`` into pynput key objects.

    Returns a tuple of ``(frozenset_of_modifiers, trigger_key_or_None)``.
    Modifier-only combos (e.g. ``'ctrl+cmd'``) are valid — *trigger* is
    ``None`` and the hotkey activates when all modifiers are held.
    """
    if pynput_keyboard is None:
        raise RuntimeError("pynput is not installed")

    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty hotkey string")

    modifiers: set = set()
    trigger = None

    for part in parts:
        mapped = _MODIFIER_MAP.get(part)
        if mapped:
            key_obj = getattr(pynput_keyboard.Key, mapped, None)
            if key_obj is not None:
                modifiers.add(key_obj)
        else:
            # It's a regular key
            if len(part) == 1:
                trigger = pynput_keyboard.KeyCode.from_char(part)
            else:
                key_obj = getattr(pynput_keyboard.Key, part, None)
                if key_obj is not None:
                    trigger = key_obj
                else:
                    raise ValueError(f"unknown key: {part}")

    if not modifiers and trigger is None:
        raise ValueError("hotkey must contain at least one key")

    return frozenset(modifiers), trigger


# The numeric pad's keys on Windows, which its layouts leave out.
_WINDOWS_NUMERIC_PAD = {**{str(digit): 0x60 + digit for digit in range(10)},
                        "*": 0x6A, "-": 0x6D, ".": 0x6E, "/": 0x6F}


def _codes_of_the_keys_typing(char: str) -> frozenset:
    """The codes (pynput's ``KeyCode.vk``) of the keys that type *char*, with
    Shift or without, on the keyboard in use. Empty when they cannot be told,
    and on X11, where a code stands for a character and not for a key.

    The character pynput tells of a key depends on the modifiers held, and a
    hotkey holds some: Ctrl+D is ``'\\x04'`` on Windows, Option+D ``'∂'`` on
    macOS. The code stays the key's.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            codes = {_WINDOWS_NUMERIC_PAD.get(char)}
            typed_by = ctypes.windll.user32.VkKeyScanW(ctypes.c_wchar(char)) & 0xFFFF
            if typed_by != 0xFFFF:
                codes.add(typed_by & 0xFF)  # The rest is Shift, Ctrl and Alt
            elif char.isascii() and char.isalnum():
                # A Greek or Cyrillic layout types no Latin letter, and keeps
                # the code of each on its key.
                codes.add(ord(char.upper()))
            return frozenset(codes - {None})
        if sys.platform == "darwin":
            from pynput._util.darwin import keycode_context, keycode_to_string
            no_modifier, shift = 0, 2
            with keycode_context() as layout:
                return frozenset(code for code in range(128) if char in (
                    keycode_to_string(layout, code, no_modifier),
                    keycode_to_string(layout, code, shift)))
    except Exception as exc:
        debug_log(f"the key that types the hotkey's {char!r} is not known: {exc!r}", "dictation")
    return frozenset()


# ---------------------------------------------------------------------------
# Stream cleanup
# ---------------------------------------------------------------------------

def _close_stream(stream: Any) -> None:
    """Stop and close a sounddevice InputStream, swallowing errors."""
    if stream is None:
        return
    with portaudio_lock:
        try:
            stream.stop()
        except Exception as exc:
            debug_log(f"stream.stop() failed: {exc}", "dictation")
        try:
            stream.close()
        except Exception as exc:
            debug_log(f"stream.close() failed: {exc}", "dictation")


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------


class DictationEngine:
    """Hold-to-dictate engine.

    Parameters
    ----------
    whisper_model_ref : callable
        ``lambda`` returning the shared Whisper model (or *None* if not ready).
    whisper_backend_ref : callable
        ``lambda`` returning ``"mlx"`` or ``"faster-whisper"``.
    mlx_repo_ref : callable
        ``lambda`` returning the MLX HuggingFace repo string (or *None*).
    hotkey : str
        Hotkey combination, e.g. ``"ctrl+shift+d"``.
    sample_rate : int
        Audio sample rate (should match Whisper expectations, default 16000).
    on_dictation_start : callable | None
        Called when recording starts (for face state, listener pause, etc.).
    on_dictation_processing_start : callable | None
        Called when nothing records any more and captured audio is being
        transcribed and pasted: usually once the user has released the hotkey
        and the stop beep has played. Used by the UI to switch the face into a
        "processing" state.
    on_dictation_end : callable | None
        Called when nothing is recorded, transcribed or pasted any more, and
        no press is still looking for its microphone. Every
        ``on_dictation_start`` is followed by one, and only one: dictations
        that overlap share theirs. The three are called one at a time, in the
        order things happen, and must not call the engine back.
    transcribe_lock : threading.Lock | None
        Lock shared with the voice listener to serialise Whisper calls.
    on_dictation_result : callable | None
        Called with ``(entry_dict)`` after a successful dictation is saved
        to history. Used by the UI to update the history window.
    """

    def __init__(
        self,
        whisper_model_ref: Callable[[], Any],
        whisper_backend_ref: Callable[[], Optional[str]],
        mlx_repo_ref: Callable[[], Optional[str]],
        hotkey: str = "ctrl+shift+d",
        sample_rate: int = 16000,
        on_dictation_start: Optional[Callable[[], None]] = None,
        on_dictation_processing_start: Optional[Callable[[], None]] = None,
        on_dictation_end: Optional[Callable[[], None]] = None,
        on_microphone_missing: Optional[Callable[[], None]] = None,
        transcribe_lock: Optional[threading.Lock] = None,
        on_dictation_result: Optional[Callable] = None,
        history: Optional[DictationHistory] = None,
        voice_device: Optional[str] = None,
        filler_removal: bool = False,
        custom_dictionary: Optional[list] = None,
        whisper_language: Optional[str] = None,
        cfg: Any = None,
        chat_model: str = "gemma4:e2b",
        thinking: bool = False,
    ) -> None:
        self._whisper_model_ref = whisper_model_ref
        self._whisper_backend_ref = whisper_backend_ref
        self._mlx_repo_ref = mlx_repo_ref
        self._target_sample_rate = sample_rate  # Whisper expects this rate
        self._stream_sample_rate = sample_rate  # Actual device rate (may differ)
        self._on_dictation_start = on_dictation_start
        self._on_dictation_processing_start = on_dictation_processing_start
        self._on_dictation_end = on_dictation_end
        # A press that did not find its microphone (the daemon tells the
        # listener, which then looks for it often again).
        self._on_microphone_missing = on_microphone_missing
        self._on_dictation_result = on_dictation_result
        self._transcribe_lock = transcribe_lock or threading.Lock()
        self.history = history or DictationHistory()
        self._voice_device = voice_device
        self._filler_removal = filler_removal
        self._custom_dictionary = custom_dictionary or []
        self._cfg = cfg
        # The language Whisper transcribes in, as for the listener; None: it detects.
        self._whisper_language = whisper_language
        # Whether the setting asks for Whisper's voice detector, as for the
        # listener: a press with nothing said then pastes nothing. A detector
        # that has failed is skipped by `whisper_vad.transcribe` for the
        # whole process, whoever saw it fail.
        self._whisper_vad = bool(getattr(cfg, "whisper_vad", True))
        self._chat_model = chat_model
        self._thinking = thinking

        # Parse hotkey
        self._modifiers, self._trigger = parse_hotkey(hotkey)
        self._trigger_codes: frozenset = frozenset()  # Read from the keyboard by start()
        self._hotkey_str = hotkey

        # State
        self._recording = False
        self._hands_free = False  # True when in continuous (double-tap) mode
        self._audio_frames: list = []
        self._stream: Optional[Any] = None
        self._listener: Optional[Any] = None
        self._pressed_modifiers: set = set()
        self._trigger_held = False
        self._record_start_time: float = 0.0
        self._lock = threading.Lock()
        self._started = False
        # Monotonic recording-session token. Each press increments it; the
        # _begin_recording worker only mutates engine state while its token
        # is still current, so a stale worker from a superseded press can
        # never clobber a newer session or leak a live stream.
        self._session = 0

        # The dictations told of (``on_dictation_start``) and not over, by
        # session token: True while one records, False while its words are
        # being transcribed and pasted. There are several when he presses
        # again before the words of the last one are pasted. ``_end_owed`` is
        # True from a start told until the end is. ``_telling_lock`` is held
        # over each change and the callback it calls for, so the listener is
        # told of the steps in the order they happen. It is never waited for
        # on the hotkey's thread, nor with ``_lock`` held.
        self._told_of: dict[int, bool] = {}
        self._end_owed = False
        self._telling_lock = threading.Lock()

        # Double-tap detection for hands-free mode
        self._last_hotkey_release_time: float = 0.0
        self._double_tap_window: float = 0.4  # seconds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start listening for the hotkey."""
        if pynput_keyboard is None:
            debug_log("pynput not installed — dictation disabled", "dictation")
            return
        if sd is None:
            debug_log("sounddevice not available — dictation disabled", "dictation")
            return
        if self._started:
            return

        # macOS 26+ enforces that TSM (Text Services Manager) calls happen on
        # the main dispatch queue.  pynput's keyboard Listener runs a CGEventTap
        # on a background thread whose callback triggers TSM input-source
        # queries, violating this assertion and crashing the process (SIGTRAP).
        # Disable pynput on macOS 26+ until an alternative backend is available.
        if sys.platform == "darwin":
            try:
                mac_ver = platform.mac_ver()[0]
                major = int(mac_ver.split(".")[0]) if mac_ver else 0
            except (ValueError, IndexError):
                major = 0
            if major >= 26:
                debug_log(
                    f"pynput disabled on macOS {mac_ver} "
                    "(TSM main-thread assertion)", "dictation",
                )
                print(
                    "  ⚠️  Dictation is not available on macOS 26+ "
                    "(pynput keyboard listener incompatibility)",
                    flush=True,
                )
                return

        trigger_char = getattr(self._trigger, "char", None)
        if trigger_char:
            self._trigger_codes = _codes_of_the_keys_typing(trigger_char)

        self._listener = pynput_keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
            win32_event_filter=self._windows_tells,
        )
        self._listener.start()
        self._started = True
        debug_log(f"dictation engine started (hotkey: {self._hotkey_str})", "dictation")

    def stop(self) -> None:
        """Stop the dictation engine and clean up."""
        if self._recording:
            self._stop_recording(discard=True)
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._started = False
        debug_log("dictation engine stopped", "dictation")

    @property
    def is_recording(self) -> bool:
        return self._recording

    def set_on_dictation_result(self, callback: Optional[Callable]) -> None:
        """Set the callback invoked after a successful dictation."""
        self._on_dictation_result = callback

    # ------------------------------------------------------------------
    # Key event handlers
    # ------------------------------------------------------------------

    def _windows_tells(self, _message, key) -> bool:
        """pynput's filter: False leaves *key* (``KBDLLHOOKSTRUCT``) untold.

        When the paste lets go of AltGr, Windows lets go of the left Ctrl it
        adds to it, and may not mark it as sent."""
        return not (key.scanCode & _ADDED_BY_WINDOWS and _paste_keys.include(injected=True))

    def _key_matches(self, key, target) -> bool:
        """Whether *key*, as pynput tells of it, is *target*, a key of the
        hotkey: a named one (a modifier, F9) or the one that types a
        character."""
        if target is None:
            return False
        name = getattr(target, "name", None)
        if name is not None:
            return getattr(key, "name", None) == name
        code = getattr(key, "vk", None)
        if self._trigger_codes and code is not None:
            return code in self._trigger_codes
        return (getattr(key, "char", None) or "").lower() == target.char

    def _all_modifiers_held(self) -> bool:
        """Return True when every required modifier is currently pressed."""
        return all(
            m in self._pressed_modifiers or any(
                getattr(p, "name", None) == getattr(m, "name", None)
                for p in self._pressed_modifiers
            )
            for m in self._modifiers
        )

    def _on_key_press(self, key, injected: bool = False) -> None:
        if _paste_keys.include(injected):
            return

        # Escape always stops hands-free recording
        if self._hands_free and self._recording:
            if getattr(key, "name", None) == "esc":
                debug_log("hands-free stopped via Escape", "dictation")
                self._stop_recording()
                return

        # Track the hotkey's keys currently held. The OS repeats a held
        # key's press; only a fresh press may start a recording, so a press
        # that was refused (no microphone, Whisper not loaded) is not retried
        # until its keys are released.
        fresh_press = True
        if any(self._key_matches(key, m) for m in self._modifiers):
            fresh_press = key not in self._pressed_modifiers
            self._pressed_modifiers.add(key)
        elif self._key_matches(key, self._trigger):
            fresh_press = not self._trigger_held
            self._trigger_held = True

        # In hands-free mode, hotkey press stops recording
        if self._hands_free and self._recording:
            mods_held = self._all_modifiers_held()
            if self._trigger is not None:
                if mods_held and self._key_matches(key, self._trigger):
                    debug_log("hands-free stopped via hotkey", "dictation")
                    self._stop_recording()
                    return
            elif mods_held and len(self._pressed_modifiers) >= len(self._modifiers):
                debug_log("hands-free stopped via hotkey", "dictation")
                self._stop_recording()
                return

        # Check activation condition
        if fresh_press and not self._recording:
            mods_held = self._all_modifiers_held()

            if self._trigger is not None:
                trigger_match = self._key_matches(key, self._trigger)
                if mods_held and trigger_match:
                    self._start_recording()
            else:
                if mods_held and len(self._pressed_modifiers) >= len(self._modifiers):
                    self._start_recording()

    def _on_key_release(self, key, injected: bool = False) -> None:
        if _paste_keys.include(injected):
            return

        # Remove from pressed set
        self._pressed_modifiers.discard(key)
        for m in list(self._pressed_modifiers):
            if getattr(m, "name", None) == getattr(key, "name", None):
                self._pressed_modifiers.discard(m)
        if self._key_matches(key, self._trigger):
            self._trigger_held = False

        # In hands-free mode, key release does NOT stop recording
        if self._hands_free:
            return

        # Normal hold-to-dictate: any required key released → stop
        if self._recording:
            trigger_released = self._key_matches(key, self._trigger)
            modifier_released = any(
                self._key_matches(key, m) for m in self._modifiers
            )
            if trigger_released or modifier_released:
                # Check for double-tap: if released quickly, transition to hands-free
                now = time.time()
                hold_duration = now - self._record_start_time
                if hold_duration < self._double_tap_window:
                    time_since_last = now - self._last_hotkey_release_time
                    if time_since_last < self._double_tap_window:
                        # Double-tap detected → switch to hands-free
                        self._hands_free = True
                        debug_log("hands-free mode activated (double-tap)", "dictation")
                        self._last_hotkey_release_time = 0.0
                        return
                    # First quick tap — stop recording but remember the time
                    self._last_hotkey_release_time = now
                else:
                    self._last_hotkey_release_time = 0.0
                self._stop_recording()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _start_recording(self) -> None:
        # Flip state only, then hand the heavy work (device query, stream
        # open/start, beep) to a worker thread. This runs on the pynput
        # hook thread: Windows silently unhooks callbacks that take too
        # long, and opening PortAudio streams there raced other audio
        # threads into native aborts.
        with self._lock:
            if self._recording:
                return
            token = self._session + 1
            if not self._start_worker(self._begin_recording, token):
                return
            # Before ``_recording``, which the callback of the last stream
            # reads until it has closed: the ceiling and the double tap are
            # both timed from this press.
            self._record_start_time = time.time()
            self._recording = True
            self._hands_free = False  # Still on after a double tap that was refused
            self._session = token

    def _start_worker(self, target: Callable[..., None], *args: Any) -> bool:
        """Run *target* on a thread of its own. False when none can be had:
        the caller then leaves everything as it is. Called with ``_lock``
        held, so the worker finds the state the caller goes on to set."""
        try:
            threading.Thread(target=target, args=args, daemon=True).start()
        except RuntimeError as exc:
            debug_log(f"no thread for {target.__name__}: {exc}", "dictation")
            return False
        return True

    def _abandon_session(self, token: int) -> None:
        """Roll back a press that was refused or failed, and tell what goes on
        without it. Does nothing when its key was let go since:
        ``_stop_recording`` has seen to it, and the state may be a newer
        press's."""
        with self._lock:
            if self._session != token or not self._recording:
                return
            self._recording = False
        self._tell_it_is_over(token)

    # ------------------------------------------------------------------
    # What the listener is told
    # ------------------------------------------------------------------

    def _tell(self, callback: Optional[Callable[[], None]], name: str) -> None:
        if callback is None:
            return
        try:
            callback()
        except Exception as exc:
            debug_log(f"{name} callback error: {exc}", "dictation")

    def _begin_if_still_wanted(self, token: int) -> bool:
        """Begin the recording of the press *token*, and tell that it starts.
        False, with nothing told, when its key was let go before."""
        with self._telling_lock:
            with self._lock:
                if self._session != token or not self._recording:
                    return False
                self._audio_frames = []
            self._told_of[token] = True
            self._end_owed = True
            self._tell(self._on_dictation_start, "on_dictation_start")
        return True

    def _tell_it_is_transcribed(self, token: int) -> bool:
        """The recording of the press *token* has stopped and its words are
        about to be transcribed: tell so, unless another one records. False
        when it never began, its key let go before."""
        with self._telling_lock:
            if token not in self._told_of:
                return False
            self._told_of[token] = False
            if not any(self._told_of.values()):
                self._tell(self._on_dictation_processing_start, "on_dictation_processing_start")
        return True

    def _tell_it_is_over(self, token: int) -> None:
        """Nothing is left to do for the press *token*, whether it recorded or
        not: tell what goes on without it. That is the end when no dictation
        is left, unless another press still looks for its microphone: it comes
        here in its turn, or records and owes the end itself."""
        with self._telling_lock:
            it_recorded = self._told_of.pop(token, False)
            if self._told_of:
                debug_log("a press is over while a dictation goes on: the listener stays paused", "dictation")
                if it_recorded and not any(self._told_of.values()):
                    self._tell(self._on_dictation_processing_start, "on_dictation_processing_start")
                return
            if not self._end_owed:
                return
            with self._lock:
                another_press_looks = self._recording
            if another_press_looks:
                debug_log("a dictation is over while a press looks for its microphone: "
                          "the listener stays paused", "dictation")
                return
            self._end_owed = False
            self._tell(self._on_dictation_end, "on_dictation_end")

    def _find_input(self) -> Optional[int]:
        """The input ``voice_device`` selects, None for the system default.

        Looked up in the device list as PortAudio last read it; on a miss the
        list is read afresh, when no stream is open, and looked up again, so a
        microphone connected since is found. Raises ``InputDeviceNotFound``
        when it is still missing; an index that named no input when the app
        started is not looked for again.
        """
        try:
            with portaudio_lock:
                return resolve_input_device(self._voice_device, sd.query_devices)
        except IndexNamesNoInput:
            raise
        except InputDeviceNotFound:
            try:
                devices = refresh_input_devices(sd_backend=sd)
            except DeviceListUnavailable as exc:
                debug_log(f"dictation could not read the device list afresh: {exc}", "dictation")
                raise InputDeviceNotFound("the device list could not be read afresh") from exc
            if devices is None:
                debug_log("dictation kept the device list it has: a stream is open", "dictation")
                raise
            debug_log("dictation read the device list afresh", "dictation")
            return resolve_input_device(self._voice_device, lambda: devices)

    def _begin_recording(self, token: int) -> None:
        """Worker: open the audio stream and start capturing."""
        # Resolve the microphone before anything announces a recording: a
        # named one that matches no input gets no beep and no other input.
        # This comes before the Whisper check, so a press without its
        # microphone is told so while Whisper is still loading too.
        try:
            device = self._find_input()
        except InputDeviceNotFound:
            debug_log("dictation input device did not match an available microphone", "dictation")
            self._abandon_session(token)
            print("  ❌ Dictation: selected microphone not found. Choose an available input in Settings.", flush=True)
            self._tell(self._on_microphone_missing, "on_microphone_missing")
            return
        except Exception as exc:
            debug_log(f"dictation input device lookup failed: {exc}", "dictation")
            self._abandon_session(token)
            return

        # Check Whisper readiness
        model = self._whisper_model_ref()
        backend = self._whisper_backend_ref()
        if model is None and backend != "mlx":
            debug_log("whisper model not loaded, dictation skipped", "dictation")
            self._abandon_session(token)
            return

        # Notify listeners (face state, pause main listener). A press that was
        # released/superseded while the worker was starting up ends here.
        if not self._begin_if_still_wanted(token):
            return
        input_label = "system default" if device is None else device
        debug_log(f"dictation recording started (input: {input_label})", "dictation")

        # Play start beep
        _play_beep(_get_start_beep())

        # Check whether session was cancelled while the beep was playing
        with self._lock:
            if self._session != token or not self._recording:
                return

        # Open dedicated audio stream.
        # Always use the device's native sample rate to avoid PortAudio errors
        # (e.g. -50 on macOS when requesting 16 kHz on a 48 kHz device).
        # Audio is resampled to the Whisper target rate after recording.
        # The microphone is resolved again in the hold that opens it: another
        # thread may have re-read the device list since, and an index is
        # only valid for the list it was read from.
        try:
            with portaudio_lock:
                device = resolve_input_device(self._voice_device, sd.query_devices)
                stream_kwargs: dict[str, Any] = {}
                if device is not None:
                    stream_kwargs["device"] = device
                try:
                    if "device" in stream_kwargs:
                        dev_info = sd.query_devices(stream_kwargs["device"])
                    else:
                        dev_info = sd.query_devices(kind="input")
                    native_rate = int(dev_info.get("default_samplerate", self._target_sample_rate))
                except Exception:
                    native_rate = self._target_sample_rate
                with _suppress_stderr():
                    stream, self._stream_sample_rate, _channels = open_input_stream(
                        native_rate,
                        100,
                        stream_kwargs,
                        callback=self._audio_callback,
                        serialise=True,
                        sd_backend=sd,
                        lock=portaudio_lock,
                    )
            if self._stream_sample_rate != self._target_sample_rate:
                debug_log(f"dictation stream at native {self._stream_sample_rate} Hz (will resample to {self._target_sample_rate})", "dictation")
        except Exception as exc:
            debug_log(f"failed to open dictation audio stream: {exc}", "dictation")
            self._abandon_session(token)
            print("  ❌ Dictation: the microphone could not be opened. Check it is connected.", flush=True)
            return

        try:
            with portaudio_lock:
                stream.start()
        except Exception as exc:
            debug_log(f"failed to start dictation audio stream: {exc}", "dictation")
            _close_stream(stream)
            self._abandon_session(token)
            return

        # The hotkey may have been released (or pressed again, starting a
        # newer session) while the stream was opening on this worker. Only
        # the still-current session may store its stream; anything else is
        # torn down instead of leaking a live microphone capture.
        with self._lock:
            if self._session == token and self._recording:
                self._stream = stream
                stream = None
        if stream is not None:
            debug_log("dictation session superseded before stream opened, closing", "dictation")
            _close_stream(stream)

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """sounddevice callback — accumulate audio frames."""
        # ``self._recording`` is read without the engine lock.  This is safe
        # because writes happen under the lock in _start_recording and
        # _stop_recording, and a single-word bool read/write is atomic under
        # the GIL.  Worst case is one extra frame captured just after stop
        # or one missed frame just after start — both benign.
        if not self._recording:
            return
        # Safety ceiling prevents unbounded memory growth if left unattended (e.g. in hands-free mode)
        if self._record_start_time > 0 and (time.time() - self._record_start_time) > _MAX_RECORDING_SECONDS:
            debug_log("dictation reached maximum duration safety ceiling, stopping", "dictation")
            self._stop_recording()
            return
        self._audio_frames.append(indata[:, 0].copy())

    def _stop_recording(self, discard: bool = False) -> None:
        # Flip state and snapshot the work queue atomically, under minimal
        # lock scope.  All heavy work (stream teardown, beep, transcribe,
        # paste) then runs off-thread so the pynput hotkey callback can
        # return immediately.  This matters on Windows: low-level keyboard
        # hooks are silently removed by the OS when a callback takes more
        # than ~5 s, which leaves pynput in an inconsistent state and can
        # segfault on the next Controller.press/release issued by the paste
        # thread (issue #184).
        with self._lock:
            if not self._recording:
                return
            stream, audio_frames, token = self._stream, self._audio_frames, self._session
            if not discard and not self._start_worker(
                    self._finalise_and_transcribe, stream, audio_frames, self._record_start_time, token):
                return  # It records on: the next release, or the ceiling, tries again
            self._recording = False
            self._hands_free = False
            self._stream = None
            self._audio_frames = []

        if discard:
            # Shutdown path: this recording is torn down before returning. The
            # words of an earlier one may still be transcribed; its worker
            # then tells the end.
            _close_stream(stream)
            self._tell_it_is_over(token)

    def _finalise_and_transcribe(
        self,
        stream: Any,
        audio_frames: list,
        start_time: float,
        token: int,
    ) -> None:
        """Worker: close stream, play beep, transcribe, paste.

        Runs on a background thread so the pynput hotkey callback returns
        immediately.  See ``_stop_recording`` for the rationale.

        Whatever fails on the way, the end is told: the voice listener stays
        paused until then.
        """
        try:
            _close_stream(stream)
            _play_beep(_get_stop_beep())

            duration = time.time() - start_time
            debug_log(f"dictation recording stopped ({duration:.1f}s)", "dictation")

            if self._tell_it_is_transcribed(token):
                self._transcribe_and_paste(audio_frames)
            else:
                debug_log("hotkey released before the recording began: nothing to transcribe", "dictation")
        except Exception as exc:
            debug_log(f"dictation finalise error: {exc}", "dictation")
        finally:
            self._tell_it_is_over(token)

    # ------------------------------------------------------------------
    # Transcription & paste
    # ------------------------------------------------------------------

    def _transcribe_and_paste(self, frames: list) -> None:
        try:
            if not frames:
                debug_log("no audio frames captured", "dictation")
                return

            audio = np.concatenate(frames)

            # Resample to target rate if stream ran at a different rate
            if self._stream_sample_rate != self._target_sample_rate:
                audio = _resample(audio, self._stream_sample_rate, self._target_sample_rate)

            # Require at least 0.3s of audio
            if len(audio) < self._target_sample_rate * 0.3:
                debug_log("audio too short for transcription", "dictation")
                return

            text = self._transcribe(audio)

            # Apply custom dictionary corrections
            if text and self._custom_dictionary:
                text = _apply_custom_dictionary(text, self._custom_dictionary)

            # LLM-based filler word removal
            if text and self._filler_removal:
                text = _llm_clean_dictation(text, self._cfg, model=self._chat_model, thinking=self._thinking)

            if text:
                duration = len(audio) / self._target_sample_rate
                debug_log(f"dictation result: {text!r}", "dictation")
                _clipboard_paste(text)
                # Persist to history
                entry = self.history.add(text, duration=duration)
                if self._on_dictation_result:
                    try:
                        self._on_dictation_result(entry)
                    except Exception:
                        pass
            else:
                debug_log("empty transcription — no paste", "dictation")
        except Exception as exc:
            debug_log(f"dictation transcribe/paste error: {exc}", "dictation")

    def _transcribe(self, audio) -> str:
        """Transcribe audio using the shared Whisper model."""
        backend = self._whisper_backend_ref()
        model = self._whisper_model_ref()

        with self._transcribe_lock:
            if backend == "mlx":
                return self._transcribe_mlx(audio)
            elif model is not None:
                return self._transcribe_faster_whisper(model, audio)
            else:
                debug_log("no whisper model available", "dictation")
                return ""

    def _transcribe_mlx(self, audio) -> str:
        repo = self._mlx_repo_ref()
        if not repo:
            return ""
        try:
            import mlx_whisper
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=repo,
                                            language=self._whisper_language)
            text = result.get("text", "").strip() if isinstance(result, dict) else ""
            return text
        except Exception as exc:
            debug_log(f"MLX transcription error: {exc}", "dictation")
            return ""

    def _transcribe_faster_whisper(self, model, audio) -> str:
        try:
            segments, _info = transcribe_faster_whisper(
                model, audio, language=self._whisper_language, voice_detector=self._whisper_vad)
            return " ".join(seg.text for seg in segments).strip()
        except Exception as exc:
            debug_log(f"faster-whisper transcription error: {exc}", "dictation")
            return ""
