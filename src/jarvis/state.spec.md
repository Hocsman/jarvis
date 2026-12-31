# Assistant State Specification

What the assistant is doing right now, as one value the whole machine can read. Implemented in `src/jarvis/state.py`.

## Ownership

The state belongs to the core. The voice pipeline publishes it as it works, and whatever shows the assistant to the user (the orb, the dashboard, the face) reads it. It is defined in `jarvis`, and a front end imports it from `jarvis`; `jarvis` imports no front end (`desktop_app.spec.md`).

That direction is checked, not just stated: `tests/test_jarvis_does_not_import_desktop_app.py` parses every module under `src/jarvis` and fails on any import of `desktop_app`, including one inside a function or a `try` block. Nothing the pipeline needs to tell a front end may live on the front end's side of that line.

Publishing needs the standard library and debug logging only. No Qt and no desktop package is loaded to publish, so a headless run publishes exactly as a desktop run does, and nothing reads it.

## States

`JarvisState` is a closed enum. Each value is a plain string, which is what crosses processes.

| Value | Meaning | Published by |
|-------|---------|--------------|
| `ASLEEP` | The daemon is not running or not ready | The holder when it is created; the desktop app while the daemon is down or a setup wizard is open |
| `IDLE` | Awake, waiting for the wake word | The listener when its microphone first starts capturing, when her speech ends while the microphone is waited for (below), when a hot window ends, when a stop word silences her, when his question over her voice cuts her reply (that question, collected next, then publishes `LISTENING`), and again when the engine is done with the reply that stop silenced, unless a question or a dictation he started since owns the state; the listener when it stops the thinking tune because a reply is about to be spoken, or because the utterance that started it was not for her, when a turn ends and no hot window follows it (below) and when a question ends with nothing in it (below); the daemon when a dictation ends |
| `LISTENING` | Collecting a query, or a hot window is open | The listener on hearing the wake word or a hot-window follow-up; the listening state manager when a collection starts and when a hot window opens |
| `THINKING` | A query is with the reply engine | The listener's reply thread when it hands a query to the engine; the listener when a question ends with nothing in it while a reply is on its way (below) |
| `SPEAKING` | A speech engine is speaking | Each speech engine (Piper, Kokoro, Chatterbox, Kyutai) when speech starts; the listener when a question ends with nothing in it while she speaks (below) |
| `DICTATING` | Hold-to-dictate recording is active | The daemon's dictation-start callback |
| `DICTATION_PROCESSING` | Captured dictation is being transcribed and pasted | The daemon's dictation-processing callback |

The end of speech publishes nothing. What follows it (a hot window, so `LISTENING`, or `IDLE`) is the daemon's call, and an engine that stops must not guess.

While the microphone is waited for (`listening.spec.md`, Capture format and health), nothing hears a follow-up, so no hot window opens: when her speech ends the listener publishes `IDLE`, unless he is asking a question or dictating. Waiting for a microphone publishes nothing of its own. At start-up `ASLEEP` stands until the first capture, except that a reminder or a report she speaks meanwhile publishes `SPEAKING`, then `IDLE` when it ends, and a dictation ends on `IDLE`. A microphone lost mid-session leaves the state to the same publishers: a question being collected or a hot window open at the loss still ends on time, on what it publishes when it ends.

When no hot window follows a turn, the listener publishes `IDLE` in place of the state the turn left behind: `SPEAKING` once what she said of it is over, `THINKING` when she said nothing. So ends a turn the reply engine ends on no reply, a failure that follows another (`listening.spec.md`), any turn while her voice is turned off, and any turn with the hot window turned off (`hot_window_enabled`). While he asks a question or dictates, or once the next turn is with the engine, the listener publishes nothing for the turn that ends: what he has started moves the state on.

A question that ends with nothing in it ends on what she is doing. Her name alone opens a question with nothing in it yet, and `LISTENING` is published while she waits for it (`listening.spec.md`, Wake Word Mode). The hot window of a reply that ends meanwhile takes the wait's place and publishes `LISTENING` as any does. When his silence runs out with nothing collected, the listener publishes `SPEAKING` while she speaks, `THINKING` while a reply of hers is on its way, and `IDLE` otherwise. A reply stopped since it was handed over is not on its way, though the engine may still be finishing it. While he dictates the listener publishes nothing: `DICTATING` or `DICTATION_PROCESSING` stands until the daemon ends the dictation.

## Holder

`get_jarvis_state()` returns the process-wide `JarvisStateManager`. Its `state` property reads, `set_state(state)` publishes.

- **A file carries the state across processes.** The daemon runs as a subprocess in a development checkout and as a thread inside the bundled app; a file named `jarvis_state` in the system temp directory reads the same in both. It holds one enum value and nothing else.
- **Readers read the file every time**, so a reader in one process sees what a writer in another published. The in-memory value is the fallback when the file is missing, unreadable or holds a value no release defines, and the only copy on a machine with no usable temp directory.
- **A new holder always starts `ASLEEP`** and writes that to the file. The file carries state across processes during a session, not across launches, so a value left by a previous session never shows.
- **Publishing never raises.** A file that cannot be written costs the viewer its view of the state, never the user their answer, so publishers call `set_state` bare and do not wrap it. The failure is logged through `debug_log`.
- **Publishes are ordered within a process.** Timer threads, the reply thread and the speech threads publish concurrently. The memory value and the file are updated as one step, so publishes land in the order they are admitted and both end up holding the last one, and a publish held up on the disk cannot land over a later one. Readers are not held up by a publish in progress. The order is per publish call: whether a state is still true when its publisher gets its turn is the publisher's check to make. Two processes publishing to the one file are not ordered against each other.

## Readers

The desktop app reads the state and does not subscribe to it: it is published from daemon threads, and from another process in a development checkout, so polling the holder is the one mechanism that works in every layout.

- The floating orb's `StateController` polls a provider each frame (`desktop_app.spec.md`, Orb).
- The dashboard bridge polls at 5 Hz and maps the value to the HUD orb's accent and label.
- The face polls each frame.
- The daemon reads it once a second while it waits to stop for new code: only `IDLE` lets the count towards that stop run (`desktop_app.spec.md`, "Restarting for New Code").

The desktop app also publishes one value, `ASLEEP`, when the daemon stops and while the setup wizard is open, so the face and the orb do not look ready while nothing is listening.

## Tests

- `tests/test_jarvis_state.py`: the holder's contract (starts asleep, shared through the file, falls back, never raises, publishes stay ordered under concurrency) and the headless import guarantee, checked in a clean interpreter.
- `tests/test_the_suite_keeps_off_the_running_assistant.py`: what a run of the tests or of the evals publishes outside a test, the programs it starts included, goes to the run's own temp directory, never to the file of an app the developer has open.
- `tests/test_the_pipeline_publishes_its_state.py` and `TestTheListenerPublishesItsState` in `tests/test_hot_window_input.py`: each stage publishes the state it enters, read back through the same reader a viewer uses.
- `tests/test_his_question_cuts_her_reply.py`: his question over her voice cuts her reply and leaves `LISTENING` while his question is collected.
- `tests/test_a_turn_without_a_reply.py`: a turn the engine fails goes through the states a reply goes through, and one no hot window follows ends on `IDLE`, unless he has started something since.
- `TestHerNameAloneThenSilence` in `tests/test_hot_window_input.py`, and the tests on her name alone and on what follows a stop in `tests/test_elle_entend_pendant_qu_elle_reflechit.py`: a question that ends with nothing in it ends on what she is doing, a reply that was stopped keeps neither the tune nor `THINKING`, and its end, or its failure, leaves the tune and the state of a question asked since alone.
- `tests/conftest.py` gives every test its own state file, and `evals/conftest.py` every eval, so none starts from the state another left; `evals/test_evals_keep_the_core_out_of_the_repository.py` checks it for the evals.
