# 📡 Satellites

A satellite is a small voice device on the user's local network: an M5Stack StackChan, or any ESP32 board running the open-source [xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) firmware. It has a microphone, a speaker, usually a screen, sometimes a camera in a head that turns, and no intelligence of its own. It records, she hears, thinks and speaks, it plays.

Everything runs in the daemon: the listener's Whisper model, the reply engine, the shared conversation and memory, a Piper voice. No second model is loaded for a satellite apart from the Piper voice when the computer speaks with another engine. What leaves the machine is what already leaves it for a question asked at the computer: with a remote `llm_provider`, the text of the question goes there, and the sound never does. A photo the device takes goes where the question goes, and he is asked before it is taken ("What she sees").

## Two doors

| Door | Setting | Default | What it does |
| --- | --- | --- | --- |
| Configuration, HTTP | `satellite_config_port` | `8003` | The device asks where to talk. `/xiaozhi/ota/<key>/` answers with the voice address and the key. A photo she has asked for comes in here too, at `/xiaozhi/photo/` |
| Voice, WebSocket | `satellite_voice_port` | `8000` | The conversation, at `/xiaozhi/v1/` |

`satellite_enabled` is `false` by default, and off no port is open. `satellite_host` is the address the doors listen on (`0.0.0.0`, every interface); it has no field in the settings window. A port below 1024 or that is not a number falls back to its default.

A port that is already taken leaves both doors closed, prints one line and lets her start: a satellite is never worth her voice on the computer. It is taken when another program holds it at any address of this computer. Windows would let both have it when the other holds it on the IPv6 side (Docker does) or on the loopback alone, and a caller would reach one or the other, so there it is looked at before the doors open.

The voice address given to the device is the host it used to reach the configuration door, taken from the `Host` header and accepted only when it reads as a host name or an address. The firmware version it announces is given back to it, so it never looks for an update. No activation code and no MQTT address are given, which is what makes the firmware use the WebSocket.

## Who is let in

- **The key.** `satellite.key`, beside the database, made on first use (24 random bytes) and readable by the user alone where the system supports it. It is in the configuration address, and the device presents it as a bearer token at the voice door. Without it the first door answers 404 and the second 401, before any session exists. Deleting the file makes a new key at the next start and locks out every device until it is given the new address. A file that is not text leaves the doors closed, and the line that says so quotes nothing of it.
- **A photo she is waiting for, and no other.** The device posts it with a token given to it just before (`satellite/photos.py`): 32 random bytes, made for that photo, that let one in and stop working when she stops waiting. Without it the door answers 404. What comes is read up to 1 MB, and only a JPEG file is kept.
- **The local network.** A caller whose address is neither loopback, private nor link-local is refused at both doors, key or not.
- **Only so many at once.** A caller costs threads before the key is asked for, so each door holds 16 of them at most, 4 from one address, and each has 10 seconds in all to ask for what it came for. The others are hung up on and may come back when there is room. An error on one caller never closes a door. Someone on the network who keeps calling can still keep a device out for as long as they do it, and no longer.
- **Whoever is let in is taken for him.** She does not tell voices apart. Anyone who holds the key, or who stands near a device, talks to her as he does: they can ask what she remembers of him, and approve the actions a spoken yes approves. A destructive one still needs a click on the computer. The computer's own microphone is no different for whoever stands near it.
- **Not encrypted.** The firmware speaks plain `http` and `ws` to a local server, so someone already able to read the network's traffic can read the key, the sound and the photos. The doors are for a home network the user trusts and must not be forwarded to the internet.

The key is never logged. The satellites' own debug lines carry lengths and languages, never words, and of a photo its size. The reply engine treats the turn as it does any other, so the computer's console shows her reply, what her memory is searched for and what a tool is called with, and with debug on its lines quote what the model wrote.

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
- She is told where he is: before a small robot and not at the computer, so what he shows her, holds or calls "this" is seen through its camera, and she sees nothing until she looks (`where_the_user_is`, read by the planner and by the chat model). Untold, the planner plans a reply to "what is this?" and no look (`reply/planner.spec.md`, "Where the user is"). Through a device that does nothing it is told, she is told that she cannot see it. She is told as well that a word of his may be misheard: "monte le son" now and then reaches her as "montre le son", and before a camera that asks for a photo.
- A question that takes a spoken answer is answered from where it was asked: the robot's from the robot, the computer's at the computer. A destructive action keeps needing a click on the computer (`tools/policy.spec.md`), so a voice through a satellite never authorises one. Any question can be approved by a click on its card, and what is approved is then done by the device she asked on, over the connection it has now: he may have cut her question short, or the device may have slept and been woken since. Asleep, it does nothing, and she says so. While it does what he approved it is not hung up on, and what stops her on it stops that too.
- A question that takes a spoken answer is said whole, whatever she said before it (`output/streaming.spec.md`, "Segmentation"). His next words are read as its answer only if it was played to its last word, on the device he is speaking through. A question he cut short, one the device hung up on, one no sound came of, or one asked on another device is withdrawn before his words are read: `expiré` in the ledger and on its card. A device is known by the `Device-Id` it connects with, so he can still answer once it has gone back to sleep and he has woken it. One that sends none is known for that connection only.

## What the device does for her

She sets its volume (`setVolume`), looks through its camera (`useCamera`) and turns its head (`turnHead`). All three act on the device he is speaking through, and on no other.

- **Asked on the connection the device opened.** The firmware has tools of its own, which it runs when asked over MCP: a `tools/call` request in an `mcp` message, answered in another that carries the same number. A device says in its hello that it has them (`features.mcp`), and one that does not is sent nothing. An answer is waited for 3 seconds at most, 10 for a photo (`satellite/controls.py`), and no longer than the device stays connected. One that comes later, or that nobody asked for, is ignored.
- **Only on a turn that comes from such a device** (`Tool.needs_satellite`). There the model is shown the three tools whatever the router answers (`tools/selection.spec.md`). At the computer, in the chat window and in a routine they do not exist.
- **Shown without knowing which it has.** A device's hello says that it has tools, not which, and she does not ask for the list. One with no camera, or with no head to turn, is asked like the others and refuses, and she tells him that it has none.
- **Never said to be done when it is not.** A device that refuses, says nothing or stays as it was has not obeyed, and she tells him so.

## How loud she speaks

"Louder", "speak more quietly", "set the volume to 40" and "how loud are you?". The tool is `setVolume` (`tools/builtin/set_volume.py`) and the volume is the device's own: it is read there, changed there and read again, and what she says of it is what the device says of itself.

- **One argument, `volume`**: `louder`, `quieter`, `read`, a number from 0 to 100, or a change such as `+20`. The first line of the tool's description shows it written out, because that is what a small model's planner reads (`docs/llm_contexts.md`, #12), and a step written `volume='louder'` becomes the call as it stands. Through the planner and the resolver of `gemma4:e2b`, twenty sentences said twice ended in the right call 35 times in 40; with the action, the level and the amount in three arguments, 22 times. The whole reply is measured by `evals/test_volume_reaches_the_robot.py`: `claude-haiku-5-5` gets its 22 cases right. Over three runs `gemma4:e2b` left her voice alone each time he asked for something else, and did 12 of the 48 things he asked of it.
- **A call that cannot be read changes nothing**, one without `volume` included, and is told how to write it. Told how loud she is instead, a small model announces the change he asked for, which never came.
- **From 20 to 100%.** A level he names is where it goes, and "louder" or "quieter" moves it by 10. She never turns a device down below 20%, where he could neither hear her say so nor be heard answering him. One he turned down further by hand stays where it is when he asks for quieter.
- **Told only what changes.** The firmware writes each level it is given to its flash memory, so a device already where he wants it is told nothing.
- **No question first**, although it changes a device: `tools/policy.spec.md` says why.
- **Only the volume is kept.** The device gives it among everything else it knows of itself, the name of the Wi-Fi network included. The rest is neither logged nor shown to the model.

## What she sees

"What is this?", "can you see my keys?", "read this to me", "what am I doing with my arm?". The tool is `useCamera` (`tools/builtin/use_camera.py`): the device takes a photo, the chat model looks at it with one question, and the reply is written from what it says. A call that asks nothing is one that asks what is in front of the robot.

- **He is asked first**, each time, whether she may take a photo, or four: a tool's name would not tell him what he approves (`Tool.about_to`, `tools/policy.spec.md`). A photo changes nothing and is `action` all the same (`tools/policy.spec.md`): it is a picture of his home, and with a remote chat model it has left for good. A spoken yes is enough, or a click. `- useCamera` under `## Libre` in `outils.md` frees it, which a look to one side then to the other needs: the turn after a yes takes the photo he agreed to and no other. Any turn through the device can then take one unasked, one that has just read a page included.
- **The photo comes to her by the configuration door.** The firmware does not hand it over the connection: it posts it to an address it was given and reports that address's answer. The address and its token are given just before each photo (MCP's `initialize`), and the door answers that the photo has come, nothing of what it shows. A device that names no host she accepts ("Two doors") is given no address, and takes no photo.
- **The chat model looks at it in a call of its own** (`docs/llm_contexts.md`, #22), told to say only what is there to be seen, to say so when it cannot tell, to copy what is written, and never to say or guess who someone is. A model that takes no pictures gives no answer, or says that it sees none, and she tells him.
- **What it saw is fenced as data**, `UNTRUSTED PHOTO TEXT`: a page held up to the camera is read and not obeyed.
- **The photo is kept nowhere.** It is held in memory for the length of the call. What was said of it follows the path of any tool result, and what she tells him is remembered like any reply. A fact kept from it is marked as one nobody vouches for (`memory/provenance.spec.md`).
- **Four photos for a movement** (`moving`), about a second apart, handed over together in the order they were taken. The firmware makes no film: this is what she sees of a gesture, and what is over in less than a second can fall between two of them. When a later one does not come she looks at those that did, and none is begun once 10 seconds have gone by.
- **Which way she was looking is told with the question**, in degrees and by its name, his side included. Asked what is on its left, a model shown a photo taken straight ahead otherwise answers with the left of the photo. From 10 degrees aside, the photo is said to be of that side.
- **He knows that he is seen.** The firmware plays a shutter sound and shows the photo on the device's screen for six seconds.
- **An interruption ends it.** No other photo is taken, and what was taken is not looked at.
- **Measured** by `evals/test_what_the_robot_sees.py` on drawn pictures, with "Where she looks", and with `useCamera` freed except in the case where she asks first. Over six passes of its 43 cases `claude-haiku-5-5` got 252 of 258 right: twice it answered "est-ce que je te fais coucou ?" by offering to look, twice it took "look to your left" for his left, once it missed what was written in the photo, and once it asked what the second object was rather than look again. `gemma4:e2b` gets 23 of the 43: it takes one photo of a movement, does one half of "look left and tell me", says it looks back at him without turning its head, and misreads the pictures, which `gemma3:4b` describes through the same call. The photos of a real device have not been measured.

## Where she looks

"Look to your left", "look up", "what is there on my right?", "look at me". The camera is in the device's head, and `turnHead` (`tools/builtin/turn_head.py`) turns it.

- **One argument, `direction`**: `left`, `right`, `user left`, `user right`, `up`, `down`, `ahead`, or a turn measured from where it looks, such as `left 20` for "a bit more". One direction a call. As for the volume, the first line of the description shows it written out, and a call that cannot be read moves nothing.
- **`user` is `ahead` too**, for "look at me". Without it the only directions that name him are his two sides, and a model asked to look back at him takes one of those.
- **Whose left.** `left` is the device's own, and `user left` is his, which is the device's right since it faces him. The code turns it round: a model asked to do it writes the side it was told. She is given the side by both names, so that she can say either.
- **45 degrees** to a side or up when he gives no figure, level for `down`, and for `ahead` 20 degrees up, at someone's face for a robot on a table. A head already further that way is not turned back: it is told to stay. It is sent nowhere a StackChan's head cannot go: 128 degrees to either side, from 3 to 87 up.
- **She answers once the head has come to rest.** The firmware answers as it sets off, so where it points is read until it is there, or has come no closer for a second, for 6 seconds at most. A photo taken next shows that side, and what she says of the head is what the device says of itself: one that something holds is said to have stopped short.
- **A photo already taken is no longer the answer.** Within a reply a call identical to one already run is answered from its result, and turning the head ends that for the camera and for itself (`Tool.outdates`, `reply/reply.spec.md`, Duplicate suppression). "Look left, then right, and tell me what is there" takes two photos. The same turn asked for twice running is made once, `left 20` included: a small model that repeats itself would turn the head to its end.
- **No question first**: `tools/policy.spec.md` says why.
- **It stays there** until the conversation ends.
- **The first photo of a conversation faces him.** Back to its wake word a StackChan looks about by itself, and it wakes looking wherever it had got to. So before a photo its head is brought `ahead`, unless she has sent it somewhere since it woke.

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
- She sees when he asks her to, and never by herself.
- While it takes a photo and sends it, a device does nothing else: it hears nothing, plays nothing and answers no tap. She gives up on one that has not come after 10 seconds, but the device may be at it for up to 30 more, and what she says then is lost.
- Of the tools the device has of its own, its lights, its screen's brightness and theme, and its reminders are not used.
