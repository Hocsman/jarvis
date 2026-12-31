# Dictation Engine Specification

## Overview

WisprFlow-like dictation: hold a hotkey to record speech, release to type the
transcription into the focused application. Completely independent from the
assistant pipeline (no wake words, intent judge, profiles, or TTS).

## Configuration

| Key                            | Type   | Default (per-platform)                         | Description                                     |
|--------------------------------|--------|------------------------------------------------|-------------------------------------------------|
| `dictation_enabled`           | bool   | `true`                                         | Master switch for the feature                   |
| `dictation_hotkey`            | string | Win: `"ctrl+cmd"`, macOS/Linux: `"ctrl+alt"`   | Hold-to-record hotkey combination               |
| `dictation_filler_removal`    | bool   | `false`                                        | LLM filler word removal, always on the machine  |
| `dictation_custom_dictionary` | list   | `[]`                                           | Custom replacements in `"wrong -> right"` format|

Defaults are aligned with WisprFlow. Modifier-only combos are supported
(e.g. `"ctrl+cmd"` activates when both keys are held, with no extra trigger
key required).

The hotkey is configurable as a dropdown in both the setup wizard and settings
window. The presets are `DICTATION_HOTKEY_PRESETS` in `jarvis/config.py`,
beside `_default_dictation_hotkey()`, and every platform's default is one of
them. Both dropdowns are built by `dictation_hotkey_choices()` in
`hotkeys.py`: each preset labelled with `format_hotkey_display()`, the platform
default's label ending in `(default)`. `hotkeys.py` is plain string work and
imports neither sounddevice, numpy nor pynput, so labelling a dropdown loads
none of the engine's audio or keyboard libraries. A preset added to the list
reaches both windows. A hotkey written by hand that no preset matches is added
to the dropdown as its raw value and selected, so opening either window and
saving keeps it.

## Core Flow

### Hold-to-Dictate (Standard Mode)

1. **Press hotkey** → pause main voice listener, publish the state
   `DICTATING`, close the hot window, play start beep, start recording audio
   into buffer.
2. **Hold hotkey** → audio frames accumulate in a dedicated
   `sounddevice.InputStream`.
3. **Release hotkey** → stop recording, play stop beep,
   publish `DICTATION_PROCESSING`, transcribe via shared Whisper model, apply
   post-processing pipeline, paste result into focused app via clipboard,
   resume main voice listener, publish what goes on.

Only a fresh press of the hotkey starts a recording. The OS repeats a held
key's press, and a repeat never starts one, so a press that was refused (no
microphone, Whisper not loaded) is tried again only once the hotkey is
released and pressed again.

The published state therefore moves through three distinct values across a
dictation cycle: `DICTATING` while recording, `DICTATION_PROCESSING` while the
captured audio is being transcribed / post-processed / pasted, then what goes
on once the cycle completes: `IDLE`, or `SPEAKING` or `THINKING` when she is
saying a reply or preparing one, which a dictation does not stop, or
`LISTENING` when a question he was asking is still being collected
(`state.spec.md`, "What ends takes down its own state"). A front end reading it
can show the user that their voice input has been accepted and is being
processed.

### Hands-Free Mode (Double-Tap)

1. **Quick press-and-release** (hold < 0.4 s) followed by a **second tap**
   within 0.4 s → enters hands-free mode. Recording continues until
   explicitly stopped.
2. **Stop triggers** — re-press the hotkey *or* press Escape.
3. Same post-processing pipeline as standard mode.

Hands-free lasts as long as the recording it was entered for. When that
recording is refused or fails, the next press is a hold like any other, and
letting go of it stops it.

### What the Listener Is Told

The engine tells the listener of a dictation through three callbacks:

- `on_dictation_start`: a press has found its microphone and Whisper, and
  records.
- `on_dictation_processing_start`: nothing records any more, and words are
  being transcribed.
- `on_dictation_end`: nothing is recorded, transcribed or pasted any more, and
  no press is still looking for its microphone.

**Every start is followed by one end, and only one, however the presses
fall.** The listener is paused from one to the other: with no end it would hear
nothing, her name included, and the state would stay `DICTATION_PROCESSING`,
which puts off a restart for new code (`state.spec.md`). With an end too early
it would take what he dictates for commands.

He may press the hotkey again before the words of the last dictation are
pasted. Dictations that overlap share one end, told when the last of them is
over, and what is told in between is what goes on:

| The second press | What is told |
|------------------|--------------|
| Still looks for its microphone when the first one is over | Nothing yet: he holds the key, and may be speaking already. The end waits for what comes of the press |
| Is refused (microphone not found, device list unreadable, Whisper not loaded) | Nothing of it. The end comes once the first one's words are pasted and the press is refused, whichever is last |
| Is let go before it has found its microphone | Nothing of it, as when no dictation goes on: it recorded nothing, and nothing is transcribed |
| Records | Its start. The first one finishing is not told, and the end is the second one's |
| Records, and is over before the first (too short to be transcribed, a stream that does not open) | Its start, then that words are being transcribed, the first one's. The end is the first one's |
| Is a double tap | Its start. `DICTATING` then stands until he stops it, even when the first tap's recording closes only after that start |

The callbacks are called one at a time, in the order things happen: a key let go
while the listener is still being told of the start is told after it. A callback
that raises is logged, and the next ones are called all the same.

A press or a release does its work on a thread of its own. When the system has
none to give, a press is refused, and a release leaves the recording as it is:
the hotkey pressed and let go again stops it.

### Whose Keys

The engine hears every key of the keyboard. The hotkey answers to its own keys
alone, and to his hands, not to the paste.

**Its own keys.** A modifier or a named key (F9) is told by its name. The key
that types the hotkey's letter, digit or sign is told by its code on Windows and
macOS, read from the keyboard layout when the engine starts: the character
pynput gives it changes with the modifiers held (Ctrl+D is `'\x04'` on
Windows, Option+D `'∂'` on macOS). Every key that types the character counts,
with Shift or without: a French keyboard has its digits under Shift, and on the
numeric pad too. On X11, and when the layout cannot be read, the character
tells the key, whatever its case. A hotkey that holds Shift is then best ended
on a letter: on a US keyboard, Shift+1 is told as `!`, and `ctrl+shift+1`
starts nothing.

**The paste's keys.** The paste lets go of every modifier, then types Ctrl+V.
On macOS it types V alone, with Cmd as a flag, or Cmd+V in the same way as
elsewhere if that fails. The engine hears these keys: they neither start a
dictation nor end the one he holds. The listener hears them on a thread of its
own, sometimes once the paste is over, so they are left out until 0.2 s after
the last is sent. What he does with the hotkey meanwhile depends on the system:

| System | While the paste sends its keys, and 0.2 s after |
|--------|--------------------------------------------------|
| Windows, macOS | pynput marks the keys a program sends (`injected`): those are left out, and his own count as at any other time. The left Ctrl that Windows adds to the AltGr the paste lets go of may not be marked: it is left out all the same |
| Linux (X11, uinput) | Nothing marks them: no key counts. X11 does not tell either that he lets go of a modifier the paste has let go of before him: a dictation held over the whole paste ends when he lets go of the hotkey's letter, and for a hotkey of modifiers alone, once it is pressed and let go again |

A remote desktop, an on-screen keyboard or a remapped key sends its keys too.
They can hold the hotkey, and are left out with the paste's while it sends its
own: a hotkey let go of just then is not seen to be, and the dictation goes on
until it is pressed and let go again.

**Times count from the press**, not from the moment the microphone is found:
the 0.4 s of a quick tap, and the ceiling of a recording.

## Post-Processing Pipeline

After transcription, text passes through these stages in order:

1. **Custom dictionary** — case-insensitive whole-word regex replacements
   from `dictation_custom_dictionary`. Each entry is `"wrong -> right"`.
**Dictation never leaves the machine.** The cleanup pass is pinned to the local backend rather than following `llm_provider`, unlike the four contexts that read his own sentences and honour a pin. Those carry one sentence he addressed to the assistant; this carries everything he dictates, all day, into applications that have nothing to do with her. Nothing local answering costs the cleanup and nothing else: the raw transcript is what comes back, as it already does for a timeout or an unparseable reply.

2. **LLM filler removal** (optional) — when `dictation_filler_removal` is
   enabled, sends the text to the local backend (same model as the
   assistant), whatever `llm_provider` is set to with a prompt to remove filler words (um, uh, like, you know,
   etc.) while preserving meaning. Uses a 5-second timeout; falls back to the
   unprocessed text on failure.

## Architecture

- **`pynput`** for global hotkey detection (cross-platform).
- **Clipboard-based paste** (`Ctrl+V` / `Cmd+V`) for text insertion — more
  reliable than character-by-character typing, handles Unicode. On Windows
  the write is tested on a real clipboard, that of a window station the test
  makes, so the developer's keeps what it holds
  (`tests/windows_clipboard_child.py`).
- **Shared Whisper model** via lazy reference (`lambda: voice_thread.model`)
  and backend info — no double memory usage. It transcribes in
  `whisper_language` when one is named, as the listener does, and detects
  the language otherwise. It is given no hint of his names
  (`whisper_vocabulary` and `weather_city` steer the listener alone,
  `listening.spec.md`, "The names he uses"): a word dictation gets wrong
  goes in its dictionary. With `whisper_vad` on (the default), Whisper's
  voice detector cuts what holds no speech before it decodes, as for the
  listener, so a press with nothing said pastes nothing rather than a
  phrase Whisper wrote into the silence. MLX Whisper has no detector. A
  detector that fails never costs him what he dictated: the recording is
  heard again without it. Its failure is the process's, shared with the
  listener through `jarvis/listening/whisper_vad.py`: printed once,
  whichever of them saw it, and the detector is not asked for again
  until the listener next starts (`listening.spec.md`, "Text Whisper
  Makes Out of Silence").
- **Separate `sounddevice.InputStream`** for dictation audio — avoids
  modifying the complex listener code. The echo canceller does not clean it
  (`listening.spec.md`, "Acoustic Echo Cancellation"): what she plays while
  he dictates reaches the dictation as captured.
- **Pause flag** on the main listener to prevent dictation speech being
  interpreted as commands. The engine tells the listener of each step ("What
  the Listener Is Told"; `start_dictation` in the daemon wires the callbacks
  to it). The listener holds the flag and
  publishes the states, no hot window is open or opens while he dictates, and
  what he was saying as he pressed the key ends there, so what he says after
  the dictation is not taken for the rest of it (`listening.spec.md`,
  "Hot Window Mode").
- **No PortAudio work on the pynput hook thread.** The hotkey callbacks only
  flip state; stream open/start runs on a worker thread (`_begin_recording`).
  Windows silently unhooks slow hook callbacks, and opening streams on hook
  threads risks race conditions with other audio threads. If recording is
  stopped before the worker finishes opening the stream, the worker closes it
  rather than leaking a live capture.
- **All PortAudio stream lifecycle calls** (open/start/stop/close, and
  `sd.play` for beeps) run under the process-wide
  `jarvis.utils.audio_lock.portaudio_lock`: PortAudio documents stream
  open/close as not thread safe, and unserialised calls abort the whole app
  on Windows.

### Optional Dependencies

- `sounddevice`, `numpy`, and `pynput` are optional at import time: the
  module must always import cleanly even when they are broken or missing
  (e.g. `import sounddevice` raises **OSError**, not ImportError, when the
  PortAudio shared library is absent; `pynput` can raise display errors on
  headless Linux). The daemon's dictation start-up relies on this, and in
  the bundled app the daemon runs inside the desktop app's process: a
  missing audio backend must never crash the app.

### Audio Device Handling

- The engine accepts an optional `voice_device` parameter, passed through from
  the daemon's configured device, and resolves it on every press with the
  shared resolver the wake-word listener also uses (`resolve_input_device` in
  `jarvis.utils.audio_stream`), so both record from the same microphone:
  blank, `default` or `system` is the system default input, a number is an
  index into the first device list the process read, which keeps naming the
  input at that position by its exact name once the list has been read
  afresh, and any other text is the first input-capable device whose name
  contains it, ignoring case.
- PortAudio keeps the device list it last read. A press resolves against it,
  and when the microphone is not in it, reads it afresh with
  `refresh_input_devices` and resolves again, so a microphone connected since
  is found on that press. The list is read afresh only while no stream is
  open in the process (the listener holds none while it waits for its
  microphone); otherwise the press keeps the list it has, and a PortAudio
  that will not initialise again counts as the microphone not found. An index
  that names no input on the first list is not looked for afresh. The input
  is resolved again in the hold of `portaudio_lock` that opens its stream,
  since a position in the list is only valid for the list it was read from.
- The device is resolved first, before the Whisper check and before anything
  announces a recording. A name that matches no input, even in a list read
  afresh, records nothing: no other input is opened, no start beep plays, and
  the console says the selected microphone was not found. The engine then
  calls its optional `on_microphone_missing` callback, which the daemon wires
  to the listener: a listener waiting for the same microphone goes back to
  reading the device list every 2.5 s (`listening.spec.md`). A failed device
  lookup is handled the same way, without the console line and the callback.
- A microphone unplugged while the app runs stays in the list until it is read
  afresh (the listener does so once its own stream has died and closed), so
  until then its name still matches: the start beep plays, its stream fails
  to open, the console says the microphone could not be opened, and the
  recording ends with nothing captured.
- The stream opens at the selected input's native sample rate (requesting
  16 kHz fails on many devices, e.g. PortAudio error -50 on macOS), with
  `open_input_stream`'s format negotiation, and stores the rate in
  `_stream_sample_rate`.
- If the stream rate differs from the Whisper target rate, audio is resampled
  via linear interpolation before transcription.

## Edge Cases

| Case                      | Behaviour                                         |
|---------------------------|----------------------------------------------------|
| Whisper not yet loaded    | The press is refused: no beep, nothing recorded    |
| Max recording duration    | 600 s (`_MAX_RECORDING_SECONDS`), a safety ceiling for a recording left on, in hands-free mode for one: it stops there, and what was said is transcribed and pasted |
| Empty transcription       | No paste occurs                                    |
| Concurrent with assistant | Dictation works independently; pauses listener     |
| macOS permissions         | `pynput` requires Accessibility permissions        |
| macOS 26+ (Tahoe)         | `pynput` disabled — TSM main-thread assertion crash |
| Linux / Wayland           | `pynput` requires X11 (limited Wayland support)    |
| Audio rate mismatch       | Resample via linear interpolation to Whisper rate  |
| Named microphone not connected | Device list read afresh; still missing: records nothing, opens no other input, no start beep; console line |
| Named microphone connected after start-up | Found on the next press |
| Named microphone unplugged while running | Until the list is read afresh: start beep, stream fails to open, console line, nothing recorded |
| Hotkey pressed again before the last words are pasted | The listener stays paused until neither press has anything left to look for, record, transcribe or paste |
| Hotkey pressed or let go while the last words are being pasted | Counts as at any other time. On Linux it does not while the paste sends its keys ("Whose Keys") |
| Hotkey held after a refused press | Key repeat does not retry it; the next fresh press does |
| LLM filler removal fails  | Falls back to raw transcription (5 s timeout)     |
| Custom dictionary empty   | No-op, text passes through unchanged               |

## Thread Safety

- `threading.Lock` around shared Whisper model transcription calls.
- A lock of their own keeps the callbacks to the listener in order. The
  engine's workers and `stop()` hold it while the listener is told of a step;
  the hotkey handlers never wait for it.
- One paste sends its keys at a time, over all the engines of the process: they
  share one keyboard, and a paste may outlast its engine. The hotkey handlers
  read whether keys are being sent without waiting for that lock.
- Dedicated audio stream; never touches the listener's stream.
- The `pynput` key handlers (`_on_key_press` / `_on_key_release`) must return
  quickly — Windows silently removes low-level keyboard hooks that take more
  than ~5 s to return, leaving pynput in an inconsistent state that can
  segfault on the next `Controller` call from the paste thread. `_stop_recording`
  therefore only flips state under the lock and dispatches audio-stream
  teardown, beep playback, transcription, and paste to a background thread.
  The `discard=True` path keeps the synchronous teardown so shutdown waits for
  an open recording to be closed. Two things may outlast it, each finished by
  its own worker: a stream still being opened, closed as soon as it is, and the
  words of an earlier dictation, whose end is told once they are pasted.

## Beeps

Two short beeps generated the same way as the existing `TunePlayer` sonar ping:
- **Start beep** — higher pitch (700 Hz), signals recording started.
- **Stop beep** — lower pitch (440 Hz), signals recording stopped.

## Setup Wizard

The setup wizard includes a dedicated Dictation page (between the Whisper and
MCP Servers steps) that allows users to:
- Enable/disable dictation
- Turn filler word removal on or off
- Choose the hotkey from a dropdown of presets
- View tips about hold-to-dictate and double-tap hands-free mode

Each control starts from the value in `config.json`, so re-running the wizard
keeps what was set in Settings.

## Dependencies

- `pynput>=1.8.1` — global hotkey detection and keyboard simulation. 1.8.0 is
  the first to mark the keys a program sends, and 1.8.1 mends its X11 listener.
