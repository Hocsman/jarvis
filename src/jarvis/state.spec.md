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
| `IDLE` | Awake, waiting for the wake word | The listener when its microphone first starts capturing, and when something ends, if nothing else goes on (below) |
| `LISTENING` | Collecting a query, or a hot window is open | The listener on hearing the wake word or a hot-window follow-up, and when a hot window opens; the listening state manager when a collection starts |
| `THINKING` | A query is with the reply engine | The listener's reply thread when it hands a query to the engine |
| `SPEAKING` | A speech engine is speaking | Each speech engine (Piper, Kokoro, Chatterbox, Kyutai) when speech starts |
| `DICTATING` | Hold-to-dictate recording is active | The listener when the dictation engine tells it that he holds the key |
| `DICTATION_PROCESSING` | Captured dictation is being transcribed and pasted | The listener when the dictation engine tells it that nothing records any more (`dictation.spec.md`, "What the Listener Is Told") |

The last five are also published by the listener when what was shown over them ends (below).

The end of speech publishes nothing. What follows it (a hot window, so `LISTENING`, or what goes on) is the listener's call, and an engine that stops must not guess.

## What ends takes down its own state

What she does overlaps. He asks his next question while she answers the last one, so the hot window of that answer opens while she thinks of the next. He holds the dictation key while she speaks, or while she waits for a follow-up. What begins publishes its state. What ends takes down the state it left, and no other: a state something else has published since stands.

What it puts there is what goes on (`_show_what_goes_on` in the listener), the first of these that holds:

1. he dictates: `DICTATING`, then `DICTATION_PROCESSING` once nothing records any more and his words are being transcribed;
2. she speaks, and the end of it will be told: `SPEAKING`. A stop, or a failure on the way to her voice, takes `SPEAKING` down at once, though her engine may take a moment more to be silent;
3. his question is being collected, or what he has just said may be one, and its beep has shown that she heard it: `LISTENING`;
4. she prepares an answer: `THINKING`. The turn whose reply the engine has finished writing counts no more, and neither does one stopped since it was handed over, though the engine may still be finishing it;
5. a hot window is open: `LISTENING`;
6. nothing: `IDLE`.

| What ends | Takes down |
|-----------|------------|
| A hot window, whatever ends it | `LISTENING` |
| What she had to say, when no hot window follows it | `SPEAKING`, or the `THINKING` left when none of it could be said aloud |
| A turn she says nothing of, one that fails on its way to her voice, and a stopped one, once the engine is done with it | `THINKING` or `SPEAKING` |
| All that a stop ends | `SPEAKING`, `THINKING`, or the `LISTENING` of a question being collected |
| An utterance that was not for her | the `LISTENING` its beep came with |
| His question, handed over or with nothing in it | `LISTENING` |
| A dictation | `DICTATING` or `DICTATION_PROCESSING` |

A reply his question cuts takes nothing down: the question publishes `LISTENING` in its place. A hot window opens under the same rule, because it opens a moment after her last word: in place of the `SPEAKING` that word left, it shows `LISTENING`, or what already goes on over it. So does one that does not open, his question having begun, and one that is over before it is shown. The thinking tune publishes nothing, whether it starts or stops.

- **More than the display depends on it.** The daemon waits for `IDLE` before it stops for new code (Readers, below). An `IDLE` published during a dictation would let that stop cut him off, and a state nobody takes down would put it off until his next question.
- **A reply her voice cannot say ends too.** An engine publishes `SPEAKING` as it takes a text up, before it knows whether it can synthesise it, and reports nothing of a text it could not say. The listener learns that her reply is over from the marker queued behind it (`output/tts.spec.md`), which is reached either way. When her voice could not say the last words of the reply, no hot window opens: he has nothing to follow up on.
- **When no hot window follows.** So end a reply her voice could not say, a turn the reply engine ends on no reply, a failure that follows another (`listening.spec.md`), and any turn while her voice is turned off, the hot window is turned off (`hot_window_enabled`), the microphone is waited for or he dictates.
- **While the microphone is waited for** (`listening.spec.md`, Capture format and health) nothing hears a follow-up. Waiting publishes nothing of its own. At start-up `ASLEEP` stands until the first capture, except that a reminder or a report she speaks meanwhile publishes `SPEAKING`, then `IDLE` when it ends, and a dictation ends on `IDLE`. A microphone lost mid-session changes nothing here: a question being collected or a hot window open at the loss still ends on time.
- **A dictation closes the hot window.** The one open ends, and the one about to open does not (`listening.spec.md`, Hot Window Mode). When the dictation ends, what goes on is shown: her voice, the question he was asking, or the answer she prepares.
- **His question ends on what she is doing.** Handed over, it waits for her to be silent, and she is `SPEAKING`, or its answer is prepared, and she is `THINKING`. Asked again before its answer, it is answered once (`listening.spec.md`, "The Microphone Is Always Read"), and she is shown at the first.
- **A question that ends with nothing in it** is her name alone: it opens a question with nothing in it yet, and `LISTENING` is published while she waits for it (`listening.spec.md`, Wake Word Mode). The hot window of a reply that ends meanwhile takes the wait's place. When his silence runs out with nothing collected, she goes back to what she was doing.

## Holder

`get_jarvis_state()` returns the process-wide `JarvisStateManager`. Its `state` property reads, `set_state(state)` publishes.

- **A file carries the state across processes.** The daemon runs as a subprocess in a development checkout and as a thread inside the bundled app; a file named `jarvis_state` in the system temp directory reads the same in both. It holds one enum value and nothing else.
- **Readers read the file every time**, so a reader in one process sees what a writer in another published. The in-memory value is the fallback when the file is missing, unreadable or holds a value no release defines, and the only copy on a machine with no usable temp directory.
- **A new holder always starts `ASLEEP`** and writes that to the file. The file carries state across processes during a session, not across launches, so a value left by a previous session never shows.
- **Publishing never raises.** A file that cannot be written costs the viewer its view of the state, never the user their answer, so publishers call `set_state` bare and do not wrap it. The failure is logged through `debug_log`.
- **Publishes are ordered within a process.** Timer threads, the reply thread and the speech threads publish concurrently. The memory value and the file are updated as one step, so publishes land in the order they are admitted and both end up holding the last one, and a publish held up on the disk cannot land over a later one. Readers are not held up by a publish in progress. Two processes publishing to the one file are not ordered against each other.
- **What ends looks, decides and publishes in one step** (`in_one_step`): while its block runs, no other thread of the process publishes. What begins says so first (its flag, its count), then publishes, so either the block sees it or its state lands after the block's, and the state left at the end is right in both orders. The block waits for no lock held while publishing.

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
- `tests/test_the_state_is_kept_by_whoever_set_it.py`: what ends takes down its own state and no other: a hot window, a reply that begins, one her voice cannot say on any of the four engines, his question, a dictation, a stop, each while something else goes on; the first capture leaves alone what she is saying; and the daemon hands each step of a dictation to the listener.
- `TestHerNameAloneThenSilence` in `tests/test_hot_window_input.py`, and the tests on her name alone and on what follows a stop in `tests/test_elle_entend_pendant_qu_elle_reflechit.py`: a question that ends with nothing in it ends on what she is doing, a reply that was stopped keeps neither the tune nor `THINKING`, and its end, or its failure, leaves the tune and the state of a question asked since alone.
- `tests/conftest.py` gives every test its own state file, and `evals/conftest.py` every eval, so none starts from the state another left; `evals/test_evals_keep_the_core_out_of_the_repository.py` checks it for the evals.
