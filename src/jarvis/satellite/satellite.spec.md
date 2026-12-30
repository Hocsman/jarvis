# 📡 Satellites

A satellite is a small voice device on the user's local network: an M5Stack StackChan, or any ESP32 board running the open-source [xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) firmware. It has a microphone, a speaker and usually a screen, and no intelligence of its own. It records, she hears, thinks and speaks, it plays.

Everything runs in the daemon: the listener's Whisper model, the reply engine, the shared conversation and memory, a Piper voice. No second model is loaded for a satellite apart from the Piper voice when the computer speaks with another engine. What leaves the machine is what already leaves it for a question asked at the computer: with a remote `llm_provider`, the text of the question goes there, and the sound never does.

## Two doors

| Door | Setting | Default | What it does |
| --- | --- | --- | --- |
| Configuration, HTTP | `satellite_config_port` | `8003` | The device asks where to talk. `/xiaozhi/ota/<key>/` answers with the voice address and the key |
| Voice, WebSocket | `satellite_voice_port` | `8000` | The conversation, at `/xiaozhi/v1/` |

`satellite_enabled` is `false` by default, and off no port is open. `satellite_host` is the address the doors listen on (`0.0.0.0`, every interface); it has no field in the settings window. A port below 1024 or that is not a number falls back to its default.

A port that is already taken leaves both doors closed, prints one line and lets her start: a satellite is never worth her voice on the computer. It is taken when another program holds it at any address of this computer. Windows would let both have it when the other holds it on the IPv6 side (Docker does) or on the loopback alone, and a caller would reach one or the other, so there it is looked at before the doors open.

The voice address given to the device is the host it used to reach the configuration door, taken from the `Host` header and accepted only when it reads as a host name or an address. The firmware version it announces is given back to it, so it never looks for an update. No activation code and no MQTT address are given, which is what makes the firmware use the WebSocket.

## Who is let in

- **The key.** `satellite.key`, beside the database, made on first use (24 random bytes) and readable by the user alone where the system supports it. It is in the configuration address, and the device presents it as a bearer token at the voice door. Without it the first door answers 404 and the second 401, before any session exists. Deleting the file makes a new key at the next start and locks out every device until it is given the new address. A file that is not text leaves the doors closed, and the line that says so quotes nothing of it.
- **The local network.** A caller whose address is neither loopback, private nor link-local is refused at both doors, key or not.
- **Only so many at once.** A caller costs threads before the key is asked for, so each door holds 16 of them at most, 4 from one address, and each has 10 seconds in all to ask for what it came for. The others are hung up on and may come back when there is room. An error on one caller never closes a door. Someone on the network who keeps calling can still keep a device out for as long as they do it, and no longer.
- **Whoever is let in is taken for him.** She does not tell voices apart. Anyone who holds the key, or who stands near a device, talks to her as he does: they can ask what she remembers of him, and approve the actions a spoken yes approves. A destructive one still needs a click on the computer. The computer's own microphone is no different for whoever stands near it.
- **Not encrypted.** The firmware speaks plain `http` and `ws` to a local server, so someone already able to read the network's traffic can read the key and the sound. The doors are for a home network the user trusts and must not be forwarded to the internet.

The key is never logged. The satellites' own debug lines carry lengths and languages, never words. The reply engine treats the turn as it does any other, so the computer's console shows her reply, what her memory is searched for and what a tool is called with, and with debug on its lines quote what the model wrote.

`python -m jarvis.satellite` prints the address to write into a device. It is the one place that shows the key. The installed app has no such command: there the address is put together by hand from the key file, as the README says.

## A turn

1. The device sends `listen start`. Whatever was recorded before is dropped, because some firmwares send the wake word first.
2. Its Opus packets are decoded to 16 kHz mono. Hands-free (`auto`), the Silero detector that comes with faster-whisper finds the end of speech, with the timings the microphone uses: `endpoint_silence_ms`, `vad_pre_roll_ms`, `max_utterance_ms`. Silero because a small board's microphone hisses, and WebRTC's detector takes a steady hiss for a voice that never ends. When Silero cannot load, WebRTC's takes over, at `vad_aggressiveness`. Held to talk (`manual`), the button decides, and a pause does not cut him.
3. Whisper reads it, under the listener's lock. A segment at or above `whisper_no_speech_threshold` is dropped. Nothing read is nothing asked: she keeps listening.
4. The device shows what was heard and a thinking face.
5. `daemon.answer_satellite` runs the reply engine under the shared query lock, waiting its turn as the microphone does, with `origin="robot"`.
6. Each sentence is spoken as it closes, and what he has not yet heard of the reply once it is known (`output/streaming.spec.md`, "Segmentation"). Packets leave at the speed they are heard, five ahead: the device's queue is short, and a flood is words dropped.
7. `tts stop` is sent when the last word has been heard, not when it has been sent, because a hands-free device opens its microphone on it.

While she thinks or speaks the microphone is ignored. She is interrupted by the device's `abort` (a tap, or its wake word), and on a device held to talk by the button pressed again: the voice stops at once, and a reply still being written is dropped when it arrives. An `abort` also puts the thinking face away: a device woken while she thinks goes on listening and would keep it.

What he says next is his next question, however long she goes on writing the reply he stopped. It is recorded whole and read at once, then waits its turn at the query lock. Nothing of the stopped turn reaches the device any more, except the `tts stop` that closes its voice, and that voice closes before the next one opens: a `tts stop` coming after the next `tts start` would silence the new reply.

After `IDLE_CLOSE_SEC` (30 s) without a word the connection is closed, and the device returns to its wake word with its microphone shut.

No wake word is looked for in what a satellite hears: the device has its own, or a button, so everything it sends is for her.

## One of them answers

In one room the computer's microphone and the device both hear him. Were she to answer at both, he would get two replies at once, and the device would take the computer's voice for his next words. So what he says during a conversation on a device is the device's to answer, and the computer leaves it alone.

- **A conversation lasts as long as the device is connected**: from its wake word or a tap until it hangs up or is hung up on, after `IDLE_CLOSE_SEC` without a word at the latest. The rest of the time the device sends nothing, and the computer answers to her name.
- **What counts is when he spoke**, by the times the sound was captured, and not when the computer gets to it. Said in part during a conversation, an utterance is the device's; over before the device came, or begun once it had gone, it is the computer's (`SatelliteServer.had_the_floor`). One device in a conversation is enough, whatever the others do.
- **The computer does not read it.** Whisper is not run on it, so the device does not wait behind it for its own turn, and its words reach neither the console nor the transcript the intent judge is shown at the next call. Nor are they taken for a follow-up, for the rest of a question the computer was collecting, or for the answer to one she asked there, which goes on waiting.
- **A stop still counts at the computer**, while she speaks there or a reply of hers is on its way: he may have woken the device in the middle of it. Only then is the utterance read, and nothing but a stop is taken from it.

## What `robot` means as an origin

- The reply is written to be heard (units, signs and dates in words), as for `voix`.
- The action ledger names it.
- A question that takes a spoken answer is answered from where it was asked: the robot's from the robot, the computer's at the computer. A destructive action keeps needing a click on the computer (`tools/policy.spec.md`), so a voice through a satellite never authorises one.
- A question that takes a spoken answer is said whole, whatever she said before it (`output/streaming.spec.md`, "Segmentation"). His next words are read as its answer only if it was played to its last word, on the device he is speaking through. A question he cut short, one the device hung up on, one no sound came of, or one asked on another device is withdrawn before his words are read: `expiré` in the ledger and on its card. A device is known by the `Device-Id` it connects with, so he can still answer once it has gone back to sleep and he has woken it. One that sends none is known for that connection only.

## How loud she speaks

"Louder", "speak more quietly", "set the volume to 40" and "how loud are you?" act on the device he is speaking through. The tool is `setVolume` (`tools/builtin/set_volume.py`) and the volume is the device's own: it is read there, changed there and read again, and what she says of it is what the device says of itself.

- **Asked on the connection the device opened.** The firmware has tools of its own, which it runs when asked over MCP: a `tools/call` request in an `mcp` message, answered in another that carries the same number. A device says in its hello that it has them (`features.mcp`), and one that does not is sent nothing. An answer is waited for 3 seconds at most (`satellite/controls.py`), and no longer than the device stays connected. One that comes later, or that nobody asked for, is ignored.
- **One argument, `volume`**: `louder`, `quieter`, `read`, a number from 0 to 100, or a change such as `+20`. The first line of the tool's description shows it written out, because that is what a small model's planner reads (`docs/llm_contexts.md`, #12), and a step written `volume='louder'` becomes the call as it stands. Through the planner and the resolver of `gemma4:e2b`, 18 of 20 sentences ended in the right call, each said once; with the action, the level and the amount in three arguments, 9 of 19. The whole reply is measured by `evals/test_volume_reaches_the_robot.py`: `claude-haiku-5-5` gets its 22 cases right, `gemma4:e2b` 15.
- **A call that cannot be read changes nothing**, one without `volume` included, and is told how to write it. Told how loud she is instead, a small model announces the change he asked for, which never came.
- **From 20 to 100%.** A level he names is where it goes, and "louder" or "quieter" moves it by 10. She never turns a device down below 20%, where he could neither hear her say so nor be heard answering him. One he turned down further by hand stays where it is when he asks for quieter.
- **Told only what changes.** The firmware writes each level it is given to its flash memory, so a device already where he wants it is told nothing.
- **Never said to be done when it is not.** A device that refuses, says nothing or stays as it was has not obeyed, and she tells him so.
- **No question first**, although it changes a device: `tools/policy.spec.md` says why.
- **Only on a turn that comes from such a device** (`Tool.needs_satellite`). There the model is shown the tool whatever the router answers (`tools/selection.spec.md`). At the computer, in the chat window and in a routine it does not exist.
- **Only the volume is kept.** The device gives it among everything else it knows of itself, the name of the Wi-Fi network included. The rest is neither logged nor shown to the model.

## When it fails

A device that hangs up ends its turn: a question still waiting for the query lock is not run, a reply being written is not spoken. An unreadable message, frame or packet is ignored.

What keeps him from being answered is shown on the device as an alert, unless he has already moved on:

- Whisper is still loading: he is asked to wait. Once the listener has ended without loading it, no wait will help, and it is a turn that fails.
- The turn fails: she could not answer. The console says why.
- She answered and none of it could be spoken: the alert says that she did answer, because what he asked for may be done and he is not to ask for it twice. The console has the reply and the reason.

A sentence that cannot be synthesised costs that sentence when the others are spoken. A reply with nothing to pronounce shows no alert, and the thinking face is put away.

Her voice is tried as the doors open, on a word nobody hears. A voice not on disk yet is fetched then rather than with his first question, and one that cannot speak is said on the console from the start: it is not loaded again before she is restarted.

A connected satellite counts as something in hand, so a restart for new code waits for the conversation to end. At shutdown the doors close before the wait for the turn in flight. They are waited for 3 seconds at most, since the diary is saved after them and a caller who says nothing would hold it up.

## Limits

- The voice is Piper whatever `tts_engine` says, and whether or not `tts_enabled` is on: the other engines play their sound and do not hand it over.
- Reminders, routines and the reply to an action approved by a click are spoken by the computer.
- The computer does not know which room a device is in. While he talks to one at the other end of the house, someone who calls her at the computer gets no answer there until the conversation ends. The chat window still answers.
- A device does not know what is the computer's voice. What she says there during a conversation in the same room, such as a reminder or a reply begun before he woke the device, can be taken for his words.
- Two devices awake in the same room both answer.
- Of the tools the device has of its own, only its volume is used: not its head, its lights or its camera.
