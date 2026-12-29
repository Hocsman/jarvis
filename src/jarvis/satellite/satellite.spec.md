# 📡 Satellites

A satellite is a small voice device on the user's local network: an M5Stack StackChan, or any ESP32 board running the open-source [xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) firmware. It has a microphone, a speaker and usually a screen, and no intelligence of its own. It records, she hears, thinks and speaks, it plays.

Everything runs in the daemon: the listener's Whisper model, the reply engine, the shared conversation and memory, a Piper voice. No second model is loaded for a satellite apart from the Piper voice when the computer speaks with another engine. What leaves the machine is what already leaves it for a question asked at the computer: with a remote `llm_provider`, the text of the question goes there, and the sound never does.

## Two doors

| Door | Setting | Default | What it does |
| --- | --- | --- | --- |
| Configuration, HTTP | `satellite_config_port` | `8003` | The device asks where to talk. `/xiaozhi/ota/<key>/` answers with the voice address and the key |
| Voice, WebSocket | `satellite_voice_port` | `8000` | The conversation, at `/xiaozhi/v1/` |

`satellite_enabled` is `false` by default, and off no port is open. `satellite_host` is the address the doors listen on (`0.0.0.0`, every interface); it has no field in the settings window. A port below 1024 or that is not a number falls back to its default.

A port that is already taken leaves both doors closed, prints one line and lets her start: a satellite is never worth her voice on the computer.

The voice address given to the device is the host it used to reach the configuration door, taken from the `Host` header and accepted only when it reads as a host name or an address. The firmware version it announces is given back to it, so it never looks for an update. No activation code and no MQTT address are given, which is what makes the firmware use the WebSocket.

## Who is let in

- **The key.** `satellite.key`, beside the database, made on first use (24 random bytes) and readable by the user alone where the system supports it. It is in the configuration address, and the device presents it as a bearer token at the voice door. Without it the first door answers 404 and the second 401, before any session exists. Deleting the file makes a new key at the next start and locks out every device until it is given the new address.
- **The local network.** A caller whose address is neither loopback, private nor link-local is refused at both doors, key or not.
- **Not encrypted.** The firmware speaks plain `http` and `ws` to a local server, so someone already able to read the network's traffic can read the key and the sound. The doors are for a home network the user trusts and must not be forwarded to the internet.

The key is never logged, and neither is what was said: the debug lines carry lengths and languages.

`python -m jarvis.satellite` prints the address to write into a device. It is the one place that shows the key.

## A turn

1. The device sends `listen start`. Whatever was recorded before is dropped, because some firmwares send the wake word first.
2. Its Opus packets are decoded to 16 kHz mono. Hands-free (`auto`), the Silero detector that comes with faster-whisper finds the end of speech, with the timings the microphone uses: `endpoint_silence_ms`, `vad_pre_roll_ms`, `max_utterance_ms`. Silero because a small board's microphone hisses, and WebRTC's detector takes a steady hiss for a voice that never ends. When Silero cannot load, WebRTC's takes over, at `vad_aggressiveness`. Held to talk (`manual`), the button decides, and a pause does not cut him.
3. Whisper reads it, under the listener's lock. A segment at or above `whisper_no_speech_threshold` is dropped. Nothing read is nothing asked: she keeps listening.
4. The device shows what was heard and a thinking face.
5. `daemon.answer_satellite` runs the reply engine under the shared query lock, waiting its turn as the microphone does, with `origin="robot"`.
6. Each sentence is spoken as it closes (`output/streaming.spec.md`), what is left once the reply is known. Packets leave at the speed they are heard, five ahead: the device's queue is short, and a flood is words dropped.
7. `tts stop` is sent when the last word has been heard, not when it has been sent, because a hands-free device opens its microphone on it.

While she thinks or speaks the microphone is ignored. She is interrupted by the device's `abort` (a tap, or its wake word): the voice stops at once, and a reply still being written is dropped when it arrives.

After `IDLE_CLOSE_SEC` (30 s) without a word the connection is closed, and the device returns to its wake word with its microphone shut.

No wake word is looked for in what a satellite hears: the device has its own, or a button, so everything it sends is for her.

## What `robot` means as an origin

- The reply is written to be heard (units, signs and dates in words), as for `voix`.
- The action ledger names it.
- A question that takes a spoken answer is answered from where it was asked: the robot's from the robot, the computer's at the computer. A destructive action keeps needing a click on the computer (`tools/policy.spec.md`), so a voice through a satellite never authorises one.

## When it fails

A device that hangs up ends its turn: a question still waiting for the query lock is not run, a reply being written is not spoken. A sentence that cannot be synthesised costs that sentence. A turn that raises, or Whisper still loading, shows an alert on the device. An unreadable message, frame or packet is ignored.

A connected satellite counts as something in hand, so a restart for new code waits for the conversation to end. At shutdown the doors close before the wait for the turn in flight.

## Limits

- The voice is Piper whatever `tts_engine` says, and whether or not `tts_enabled` is on: the other engines play their sound and do not hand it over.
- Reminders, routines and the reply to an action approved by a click are spoken by the computer.
- The computer's microphone does not know the satellite is speaking. In the same room it hears both, so its wake word said to the robot is answered twice.
- The device's own tools (head, lights, camera), which it offers over MCP, are not used.
