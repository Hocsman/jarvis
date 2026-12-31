"""
Jarvis Voice Assistant Daemon

Main orchestrator that coordinates listening, reply generation, and output.
"""

from __future__ import annotations
import sys
import os
from pathlib import Path
import time
import signal
import threading
import contextlib

# Fix OpenBLAS threading crash in bundled apps (must be before numpy imports)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from .utils.console import CONSOLE_TOKEN_ENV, force_utf8_console

# The secret the desktop app names for this launch. Every control line she
# prints on her console starts with it (see CHAT_IPC_PREFIX). Taken out of
# the environment before anything else runs, so no process she starts
# inherits it. Empty when no desktop app named one.
CONSOLE_TOKEN = os.environ.pop(CONSOLE_TOKEN_ENV, "")

force_utf8_console()

from typing import Callable, Optional

from .config import load_settings
from .memory.db import Database
from .memory.conversation import (
    DialogueMemory,
    settle_owed_graph_pass,
    update_diary_from_dialogue_memory,
)
from .output.tts import create_tts_engine
from .tools.registry import initialize_mcp_tools
from .debug import debug_log
from .state import JarvisState, get_jarvis_state
from .listening.listener import VoiceListener
from .utils.location import get_location_context, is_location_available

# Global instances for coordination between modules
_global_dialogue_memory: Optional[DialogueMemory] = None
_global_stop_requested: bool = False
_global_skip_shutdown_diary_update: bool = False
_warm_profile_core_listener = None  # registered callback, kept for shutdown unregister
_global_dictation_engine = None  # Dictation engine reference for history UI
# Config + DB booted by main(). Shared by the voice listener and the text-chat
# submission path so voice and text are one conversation against one store.
_global_cfg = None
_global_db = None
# The voice listener, so a reply produced on another thread can be handed
# to it rather than spoken from that thread — it speaks outside the query
# lock, and two speakers would interleave their echo bookkeeping.
_global_listener = None
# The thread that keeps reminders. Stopped before the listener, because
# a promise settled with nothing able to speak it is a broken one.
_global_reminders = None
# The pair that runs what nobody asked for this minute: the dispatcher
# decides a morning has arrived, the runner turns it into a turn of the
# reply engine. Their own thread, not the reminder scheduler's — that one
# is the only thing keeping spoken promises and must not share a failure
# surface with this.
_global_routines = None
_global_routine_runner = None
# The doors voice devices of the local network knock on, when they are open.
_global_satellites = None
# The last question she asked through one of them, as its request id, and the
# turn that asked it, which knows whether he heard it and where. Read and
# written under the query lock.
_satellite_question: Optional[tuple] = None

# Surfaces the desktop app wires in bundled mode, where stdout IPC is not
# how the two halves talk.
_confirmation_callbacks: dict = {
    "on_confirm": None,        # Callable[[PendingAction], None]
    "on_confirm_settled": None,  # Callable[[str, str], None] — id, outcome
    # Callable[[str, str, bool], None] — nom, raison, stopped
    "on_routine_trouble": None,
    # Callable[[str, str, str], None] — texte, due_local, raison
    "on_reminder_failed": None,
    "on_confirm_reply": None,  # Callable[[Optional[str]], None] - narration of a confirmed action
    # Callable[[dict], None] — projet, ok, texte: a Claude Code report
    "on_delegation_done": None,
}

# Budget of the final diary pass (shorter than normal to allow reasonable
# quit time): the summary is asked with all of it, the knowledge graph gets
# what the summary leaves.
# Desktop app's stop_daemon() should wait at least this long + buffer
SHUTDOWN_DIARY_TIMEOUT_SEC = 45.0

# Callbacks for desktop app to receive diary update progress
# Set by desktop app before calling request_stop()
_diary_update_callbacks: dict = {
    "on_token": None,  # Callable[[str], None] - called for each LLM token
    "on_status": None,  # Callable[[str], None] - called for status updates
    "on_chunks": None,  # Callable[[List[str]], None] - called with pending chunks
    "on_complete": None,  # Callable[[bool], None] - called when done (success/fail)
}

# One query at a time: voice and text share this lock so they cannot race the
# dialogue memory. Held for the duration of a single reply-engine run.
_chat_query_lock = threading.Lock()

# Per-query cancellation flag for the text-chat path. Set by
# ``cancel_active_chat_query`` (the chat window's Stop button), checked by the
# chat worker after ``run_reply_engine`` returns so the reply is dropped
# instead of displayed. This is distinct from ``request_stop`` (daemon
# lifecycle shutdown) — cancelling a chat query must not tear down the voice
# assistant.
_chat_cancel_event: Optional[threading.Event] = None

# Chat IPC protocol prefixes - desktop app intercepts lines starting with these.
# __CHAT__:        daemon -> desktop (event stream, mirrors DIARY_IPC_PREFIX)
# __CHAT_QUERY__:  desktop -> daemon (query submission, read from stdin)
# Every daemon -> desktop line (chat and diary events, STOPPING_FOR_NEW_CODE)
# is printed after CONSOLE_TOKEN. Anything she runs can print on her console,
# a tool's error or a page it read; a line without the launch's secret is
# console text, never one of these.
CHAT_IPC_PREFIX = "__CHAT__:"
CHAT_QUERY_IPC_PREFIX = "__CHAT_QUERY__:"
# __CHAT_DECISION__: desktop -> daemon. The one line on this bus that
# authorises an irreversible action, and validated accordingly.
CHAT_DECISION_IPC_PREFIX = "__CHAT_DECISION__:"
# __CHAT_CANCEL__: desktop -> daemon, a bare line. Cancels the chat query
# in flight in this process (the window's Stop button, subprocess mode).
CHAT_CANCEL_IPC_PREFIX = "__CHAT_CANCEL__"
# __CHAT_REWIND__: desktop -> daemon. Rolls the shared dialogue memory,
# where the conversation actually lives, back to before a user turn. The
# daemon answers on the __CHAT__ bus with `rewound` or `rewind_nack`.
CHAT_REWIND_IPC_PREFIX = "__CHAT_REWIND__:"
SHUTDOWN_SKIP_DIARY_COMMAND = "SHUTDOWN_SKIP_DIARY"
# desktop -> daemon, a bare line: new code is in the checkout, stop once
# nothing is in hand so the desktop app can start her again on it.
STOP_WHEN_IDLE_COMMAND = "STOP_WHEN_IDLE"
# How long nothing must have been in hand before she stops for new code.
IDLE_STOP_QUIET_SECONDS = 60.0
# daemon -> desktop, on the console: she is stopping for new code, so the
# desktop app starts her again once her process has ended.
STOPPING_FOR_NEW_CODE = "🔄 Nothing in hand: stopping to restart on the new code"


class _StopWhenIdle:
    """A stop for new code, asked for and waiting for its moment.

    The moment is ``IDLE_STOP_QUIET_SECONDS`` with nothing in hand and
    nothing heard. Anything in hand starts the count again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._asked = False
        self._quiet_since: Optional[float] = None

    def ask(self) -> None:
        with self._lock:
            self._asked = True

    @property
    def asked(self) -> bool:
        with self._lock:
            return self._asked

    def due(self, now: float, *, in_hand: bool, last_heard: float) -> bool:
        with self._lock:
            if not self._asked:
                return False
            if in_hand:
                self._quiet_since = None
                return False
            if self._quiet_since is None:
                self._quiet_since = now
            quiet_from = max(self._quiet_since, last_heard)
            return now - quiet_from >= IDLE_STOP_QUIET_SECONDS


_STOP_WHEN_IDLE = _StopWhenIdle()


def request_stop(skip_diary_update: bool = False) -> None:
    """Request the daemon to stop gracefully.

    ``skip_diary_update`` is reserved for explicit fast-stop UI paths where
    freeing local model resources is more important than the final shutdown
    diary pass. The normal stop path keeps diary saving enabled.
    """
    global _global_stop_requested, _global_skip_shutdown_diary_update
    _global_stop_requested = True
    if skip_diary_update:
        _global_skip_shutdown_diary_update = True
    # Before the diary pass, so a question nobody answered is closed with
    # the machine rather than coming back with it.
    try:
        revoke_pending_confirmation()
    except Exception as e:
        debug_log(f"pending confirmation not revoked: {e}", "tools")


def is_shutdown_diary_update_skipped() -> bool:
    """Check whether shutdown should skip the final diary update."""
    return _global_skip_shutdown_diary_update


def set_diary_update_callbacks(
    on_token=None,
    on_status=None,
    on_chunks=None,
    on_complete=None,
) -> None:
    """
    Set callbacks for diary update progress during shutdown.

    These are used by the desktop app to show a live diary update dialog.

    Args:
        on_token: Called with each LLM token as it's generated
        on_status: Called with status messages
        on_chunks: Called with the list of pending conversation chunks
        on_complete: Called when diary update completes (bool = success)
    """
    global _diary_update_callbacks
    _diary_update_callbacks["on_token"] = on_token
    _diary_update_callbacks["on_status"] = on_status
    _diary_update_callbacks["on_chunks"] = on_chunks
    _diary_update_callbacks["on_complete"] = on_complete


def get_hot_window_messages() -> list:
    """Return the part of the current conversation the model reads word for
    word, from the shared dialogue memory, as he was given it: without the
    note that follows a lost reply, which is for the models, and without the
    turns that got no reply, which the window does not count
    (`reply/reply.spec.md`, "A Reply Lost After a Tool Ran").

    Used by the chat window to populate its transcript with any prior voice
    or text turns that are still warm in memory. Returns [] if memory is
    not initialised yet.
    """
    global _global_dialogue_memory
    if _global_dialogue_memory is None:
        return []
    from .reply.engine import as_she_said_it

    return [
        {**message, "content": as_she_said_it(message["content"])}
        for message in _global_dialogue_memory.get_recent_messages(failed_turns=False)
    ]


def rewind_chat_to_user(user_index: int, content: str) -> bool:
    """Roll the shared dialogue memory back to before a user turn.

    ``content`` is the turn's text as the window shows it and
    ``user_index`` its 1-based ordinal over the window's transcript. The
    memory anchors on the text and uses the ordinal only to tell identical
    messages apart (see ``DialogueMemory.rewind_before_user_message``).
    Every turn from that one on is dropped, the turn included, so the
    caller can re-submit it and get a fresh reply.

    A question still on the table is closed as ``expiré`` first: the
    context that produced it is being rewritten, and an approval given
    without that context is what the confirmation gate exists to prevent.
    Its ledger episode is settled and the settlement announced exactly as
    a shutdown revocation does.

    Returns True when a rewind happened, False when the turn is not in
    memory, its text is ambiguous, or a query is running (the engine's
    late turn-append would resurrect turns past the rewind point).
    """
    dm = _global_dialogue_memory
    if dm is None:
        return False
    if not _chat_query_lock.acquire(blocking=False):
        debug_log("chat rewind rejected: a query is in flight", "chat")
        return False
    try:
        from .utils.redact import redact

        # The memory stores the redacted text: a typed row carries what the
        # user wrote, a seeded row already carries the redacted form.
        done = dm.rewind_before_user_message(user_index, redact(content))
        if not done and redact(content) != content:
            done = dm.rewind_before_user_message(user_index, content)
        if not done:
            debug_log(
                f"chat rewind refused: user message {user_index} is not in memory", "chat"
            )
            return False
        held = dm.take_pending()
        if held is not None:
            _settle(held, "expiré")
            announce_settled(held, "expiré")
            debug_log(f"    🙋 {held.tool} expired by a chat rewind", "tools")
        debug_log(f"chat rewound to user message {user_index}", "chat")
        return True
    finally:
        _chat_query_lock.release()


# Diary IPC protocol prefix - desktop app intercepts lines starting with this
DIARY_IPC_PREFIX = "__DIARY__:"


def _emit_ipc_event(prefix: str, event_type: str, data, debug_tag: str) -> None:
    """Emit a JSON IPC event line to stdout for the desktop app (subprocess mode).

    Shared by the diary and chat event emitters. Builds ``{"type", "data"}``,
    prints ``{CONSOLE_TOKEN}{prefix}{json}`` with flush, skips debug logging
    for ``token`` events to avoid spam, and swallows+logs emit errors so a bad
    payload never crashes the worker.
    """
    import json
    try:
        event = {"type": event_type, "data": data}
        line = f"{CONSOLE_TOKEN}{prefix}{json.dumps(event)}"
        print(line, flush=True)
        if event_type != "token":  # Don't spam for tokens
            debug_log(f"IPC event emitted: {event_type}", debug_tag)
    except Exception as e:
        debug_log(f"IPC emit error: {e}", debug_tag)


def _emit_diary_event(event_type: str, data) -> None:
    """Emit a diary update event to stdout for IPC with the desktop app.

    Used in subprocess mode where callbacks aren't available. The desktop app
    intercepts these lines and forwards them to the diary dialog.

    Args:
        event_type: One of "chunks", "token", "status", "complete"
        data: Event payload (list for chunks, str for token/status, bool for complete)
    """
    _emit_ipc_event(DIARY_IPC_PREFIX, event_type, data, "diary_ipc")


def _emit_chat_event(event_type: str, data) -> None:
    """Emit a chat event to stdout for IPC with the desktop app (subprocess mode).

    The payload never carries unredacted user text: the caller passes the
    already-redacted query to the ``start`` event.
    """
    _emit_ipc_event(CHAT_IPC_PREFIX, event_type, data, "chat_ipc")


def _notify_chat(event_type: str, data, *, callbacks: dict, use_ipc: bool) -> None:
    """Dispatch a chat event to per-call callbacks and/or the IPC stream.

    ``callbacks`` is the dict of caller-supplied callables (``on_start`` etc.),
    not a module global. ``busy`` takes no argument; all others take ``data``.
    """
    callback_map = {
        "start": "on_start",
        "token": "on_token",
        "stage": "on_stage",
        "tool": "on_tool_call",
        "complete": "on_complete",
        "busy": "on_busy",
    }
    callback_name = callback_map.get(event_type)
    if callbacks and callback_name:
        cb = callbacks.get(callback_name)
        if cb is not None:
            try:
                if event_type == "busy":
                    cb()
                else:
                    cb(data)
            except Exception:
                pass
    if use_ipc:
        _emit_chat_event(event_type, data)


@contextlib.contextmanager
def query_lock():
    """Context manager that acquires the shared voice+text query lock (blocking).

    Used by the voice path so a voice query waits for any in-flight text query
    to finish before running ``run_reply_engine`` against the shared dialogue
    memory. The text path uses a non-blocking acquire (reject-with-busy) in
    ``submit_text_query``; the voice path blocks because voice queries should
    not be silently dropped when text is running.
    """
    _chat_query_lock.acquire()
    try:
        yield
    finally:
        _chat_query_lock.release()


def cancel_active_chat_query() -> None:
    """Cancel the in-flight text-chat query, if any.

    Sets the per-query cancellation flag so the chat worker drops the reply
    when ``run_reply_engine`` returns. Distinct from ``request_stop`` (full
    daemon shutdown): this does not stop the voice listener, save the diary,
    or close the database. Used by the chat window's Stop button.
    """
    global _chat_cancel_event
    if _chat_cancel_event is not None:
        _chat_cancel_event.set()
        debug_log("chat query cancellation requested", "chat")


def submit_text_query(
    text: str,
    *,
    on_start=None,
    on_token=None,
    on_stage=None,
    on_tool_call=None,
    on_complete=None,
    on_busy=None,
    use_ipc: bool = False,
) -> None:
    """Submit a text query to the reply engine (fire-and-forget).

    Runs ``run_reply_engine`` on a worker thread with ``tts=None`` and the
    shared global dialogue memory, so text and voice are one conversation.
    Results are delivered via the per-call callbacks (bundled mode) and/or
    ``__CHAT__:`` IPC events (subprocess mode). See ``chat_window.spec.md``.

    A second submission while one is running is rejected with a ``busy``
    event rather than queued. A running query can be cancelled with
    ``cancel_active_chat_query``; the reply is then dropped (``complete(None)``)
    rather than displayed.
    """
    if not text or not text.strip():
        return

    callbacks = {
        "on_start": on_start,
        "on_token": on_token,
        "on_stage": on_stage,
        "on_tool_call": on_tool_call,
        "on_complete": on_complete,
        "on_busy": on_busy,
    }

    dm = _global_dialogue_memory
    cfg = _global_cfg
    db = _global_db
    if dm is None or cfg is None or db is None:
        # Daemon not initialised (e.g. tests that don't boot main()). Fail
        # open with a None complete so the UI doesn't hang.
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
        return

    if is_stop_requested():
        # Daemon is shutting down. Don't spawn a worker that may use db after
        # close (bundled) or write to a dead pipe (subprocess).
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
        return

    # One query at a time: voice and text share the lock.
    if not _chat_query_lock.acquire(blocking=False):
        _notify_chat("busy", None, callbacks=callbacks, use_ipc=use_ipc)
        debug_log("chat query rejected: another query is running", "chat")
        return

    # Per-query cancellation flag. The Stop button sets this so the worker
    # drops the reply instead of displaying it.
    global _chat_cancel_event
    cancel_event = threading.Event()
    _chat_cancel_event = cancel_event

    # Snapshot the redacted query for the start event. ``run_reply_engine``
    # redacts internally too; we mirror that here so the IPC stream and the
    # UI never carry raw user text even if the engine hasn't run yet.
    from .utils.redact import redact
    display_query = redact(text)

    def _worker() -> None:
        try:
            _notify_chat("start", display_query, callbacks=callbacks, use_ipc=use_ipc)
            from .reply.engine import run_reply_engine

            def _on_token(chunk: str) -> None:
                # Progressive display only — ``complete`` below still carries
                # the authoritative reply. Never let a UI/IPC hiccup kill the
                # generation the user is waiting on.
                try:
                    _notify_chat("token", chunk, callbacks=callbacks, use_ipc=use_ipc)
                except Exception as exc:
                    debug_log(f"chat token emit failed: {exc}", "chat")

            def _on_stage(stage_id: str, detail=None) -> None:
                # Which preparation phase is running, so the UI can show
                # progress during the seconds before the first token. The
                # payload keeps the neutral stage id; wording is the
                # presenting layer's job (the assistant is multilingual).
                try:
                    _notify_chat(
                        "stage", {"stage": stage_id, "detail": detail},
                        callbacks=callbacks, use_ipc=use_ipc,
                    )
                except Exception as exc:
                    debug_log(f"chat stage emit failed: {exc}", "chat")

            engine_kwargs = dict(
                db=db,
                cfg=cfg,
                tts=None,
                text=text,
                dialogue_memory=dm,
                language=None,
                origin="chat",
            )
            try:
                reply = run_reply_engine(
                    on_token=_on_token, on_stage=_on_stage, **engine_kwargs
                )
            except TypeError:
                # Engine build without progress support: fall back to the
                # buffered call rather than failing the query.
                debug_log("reply engine has no on_token/on_stage; buffered reply", "chat")
                reply = run_reply_engine(**engine_kwargs)
            if cancel_event.is_set():
                debug_log("chat query cancelled, dropping reply", "chat")
                reply = None
            _notify_chat("complete", reply, callbacks=callbacks, use_ipc=use_ipc)
        except Exception as exc:
            debug_log(f"chat query worker error: {exc}", "chat")
            try:
                _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
            except Exception:
                pass
        finally:
            global _chat_cancel_event
            if _chat_cancel_event is cancel_event:
                _chat_cancel_event = None
            _chat_query_lock.release()

    try:
        threading.Thread(target=_worker, name="jarvis-chat-query", daemon=True).start()
    except Exception:
        # If thread spawning fails, release the lock so future queries work.
        _chat_cancel_event = None
        _chat_query_lock.release()
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)


def handle_chat_query_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat-query submission (subprocess mode).

    Returns True if the line was a ``__CHAT_QUERY__:`` line and was handled
    (whether or not the query was accepted). Returns False for any other
    line, so the caller can still apply SHUTDOWN / EOF semantics.
    """
    line = line.strip()
    if not line.startswith(CHAT_QUERY_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(CHAT_QUERY_IPC_PREFIX):])
        text = payload.get("text", "")
    except Exception:
        debug_log("malformed __CHAT_QUERY__ line ignored", "chat_ipc")
        return True
    # Reject non-string payloads (e.g. {"text":[1]}) so a hostile or buggy
    # writer can't crash the stdin monitor via submit_text_query's str API.
    if not isinstance(text, str):
        debug_log("__CHAT_QUERY__ text payload is not a string, ignored", "chat_ipc")
        return True
    # In subprocess mode the reply comes back via __CHAT__: events on stdout.
    submit_text_query(text, use_ipc=True)
    return True


def handle_chat_decision_stdin_line(line: str) -> bool:
    """Parse a stdin line as a confirmation decision (subprocess mode).

    Returns True if the line was a ``__CHAT_DECISION__:`` line and was
    handled, whether or not the decision was acted on.

    Validated harder than the query line beside it, because this is the
    one message on the bus that authorises an irreversible action.
    ``approved`` must be an actual boolean: a truthy ``1`` or ``"true"``
    from a buggy writer must not run a deletion. ``isinstance(True, int)``
    is True in Python, so the check is on ``bool`` explicitly.
    """
    line = line.strip()
    if not line.startswith(CHAT_DECISION_IPC_PREFIX):
        return False

    import json
    try:
        payload = json.loads(line[len(CHAT_DECISION_IPC_PREFIX):])
    except Exception:
        debug_log("malformed __CHAT_DECISION__ line ignored", "chat_ipc")
        return True

    if not isinstance(payload, dict):
        debug_log("__CHAT_DECISION__ payload is not an object, ignored", "chat_ipc")
        return True

    request_id = payload.get("request_id")
    approved = payload.get("approved")
    if not isinstance(request_id, str) or not request_id:
        debug_log("__CHAT_DECISION__ request_id is not a string, ignored", "chat_ipc")
        return True
    if not isinstance(approved, bool):
        debug_log("__CHAT_DECISION__ approved is not a boolean, ignored", "chat_ipc")
        return True

    outcome = resolve_confirmation(request_id, approved)
    if outcome not in ("ok", "décliné"):
        # The click did not take: busy, unknown, or shutting down. The
        # question is NOT settled — the card must stay up with its
        # buttons live and its deadline running. Silently dropping a
        # decision the user correctly made is the failure this whole
        # channel exists to avoid, and it looks to them exactly like the
        # button not working.
        _emit_chat_event("confirm_nack", {
            "request_id": request_id, "outcome": outcome,
        })
    return True


def handle_chat_cancel_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat-query cancellation (subprocess mode).

    Returns True when the line was a cancel instruction and was handled,
    False for anything else so the caller can apply its own semantics.
    Cancelling with nothing in flight is a no-op, not an error: the user
    can press Stop after the engine has already returned.
    """
    if line.strip() != CHAT_CANCEL_IPC_PREFIX:
        return False
    cancel_active_chat_query()
    return True


def handle_stop_when_idle_stdin_line(line: str) -> bool:
    """Parse a stdin line as the desktop app's request to stop for new code.

    Returns True when the line was that request; the stop itself waits for
    a moment with nothing in hand (``stop_if_idle``).
    """
    if line.strip() != STOP_WHEN_IDLE_COMMAND:
        return False
    _STOP_WHEN_IDLE.ask()
    debug_log("🔄 asked to stop for new code once nothing is in hand", "jarvis")
    return True


def _nothing_in_hand() -> bool:
    """Whether a stop now would lose nothing: no question being collected
    or answered, nothing said or dictated, no query, no satellite connected,
    no Claude Code job, no routine in flight, and no question of hers waiting
    for his answer.

    A check that cannot be read counts as something in hand.
    """
    try:
        if get_jarvis_state().state != JarvisState.IDLE:
            return False
        if _chat_query_lock.locked():
            return False
        satellites = _global_satellites
        if satellites is not None and satellites.talking():
            return False
        from .projets.delegation import DELEGATIONS

        if DELEGATIONS.running() is not None:
            return False
        runner = _global_routine_runner
        if runner is not None and runner.busy():
            return False
        memory = _global_dialogue_memory
        pending = memory.peek_pending() if memory is not None else None
        if pending is not None and not pending.has_expired():
            return False
        return True
    except Exception as e:
        debug_log(f"could not tell whether anything is in hand: {e}", "jarvis")
        return False


def stop_if_idle(now: float) -> bool:
    """Stop for new code if the desktop app asked and the moment has come.

    Called once a second by the main loop. Returns True when it asked the
    daemon to stop, the usual way and with the diary. Nothing is looked at
    until the desktop app has asked.
    """
    if not _STOP_WHEN_IDLE.asked:
        return False
    listener = _global_listener
    try:
        # Words being heard or read put the stop off without starting the
        # count again: noise that opens an utterance only postpones it.
        if listener is not None and listener.hearing_now:
            return False
        last_heard = float(getattr(listener, "last_words_heard_at", 0.0) or 0.0)
    except Exception as e:
        debug_log(f"could not read the listener: {e}", "jarvis")
        return False
    if not _STOP_WHEN_IDLE.due(now, in_hand=not _nothing_in_hand(), last_heard=last_heard):
        return False
    _say(f"{CONSOLE_TOKEN}{STOPPING_FOR_NEW_CODE}")
    debug_log("🔄 stopping for new code: nothing in hand", "jarvis")
    request_stop()
    return True


def handle_chat_rewind_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat rewind instruction (subprocess mode).

    Payload is ``{"user_index": N, "content": "<text>"}`` with N 1-based.
    The verdict travels back as a ``rewound`` or ``rewind_nack`` chat event
    carrying the same ``user_index`` and never the text: the window
    truncates its transcript and re-submits only on ``rewound``, so the
    transcript and the memory cannot part ways on a refusal. Returns True
    when the line was a rewind instruction (a line with no usable ordinal
    is consumed and ignored), False for anything else.
    """
    line = line.strip()
    if not line.startswith(CHAT_REWIND_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(CHAT_REWIND_IPC_PREFIX):])
        user_index = int(payload.get("user_index"))
    except Exception:
        debug_log("malformed __CHAT_REWIND__ line ignored", "chat_ipc")
        return True
    content = payload.get("content")
    done = (
        user_index >= 1
        and isinstance(content, str)
        and rewind_chat_to_user(user_index, content)
    )
    _emit_chat_event("rewound" if done else "rewind_nack", {"user_index": user_index})
    return True


def wait_for_chat_worker(timeout_sec: float = 5.0) -> bool:
    """Wait for an in-flight chat worker to finish, bounded.

    Shutdown runs the final diary pass and closes the database. A worker
    that started just before the stop request is still inside
    ``run_reply_engine`` with that connection open, so closing it under
    them raises on a closed SQLite handle, and the diary pass races their
    writes to dialogue memory.

    Returns True when the worker finished (or none was running), False on
    timeout, in which case the caller proceeds anyway rather than
    hanging the quit, which is the lesser of the two failures.
    """
    acquired = _chat_query_lock.acquire(timeout=timeout_sec)
    if acquired:
        _chat_query_lock.release()
        return True
    debug_log(
        f"chat worker still running after {timeout_sec}s, shutting down anyway",
        "chat",
    )
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Confirmation
# ─────────────────────────────────────────────────────────────────────────────

def announce_confirmation(action, *, origin: Optional[str] = None) -> None:
    """Show a question on every surface that can display one.

    Emitted on the chat bus whatever the question's origin: the chat
    window is the surface with buttons, and a spoken question that never
    reached it would be a destructive action nobody can approve.

    The payload is what the card must show, rendered by
    ``describe_action`` rather than by the model, and the query rides
    along already redacted — these lines get logged.
    """
    from .tools.confirmation import describe_action

    try:
        described = describe_action(action.tool, action.args, action.risk)
        _emit_chat_event("confirm", {
            "request_id": action.request_id,
            "tool": action.tool,
            "risk": action.risk,
            "channel": action.channel,
            "origin": origin or action.origin,
            "shown": described.shown,
            "hazards": described.hazards,
            "ttl_sec": action.ttl_sec,
        })
        for cb in (_confirmation_callbacks.get("on_confirm"),):
            if cb is not None:
                cb(action)
    except Exception as e:
        debug_log(f"confirmation announce failed: {e}", "chat_ipc")


def _settle(action, outcome: str) -> None:
    """Close a question's ledger episode."""
    db = _global_db
    if db is None or not hasattr(db, "record_action"):
        return
    try:
        db.record_action(
            tool=action.tool, args=action.args, risk=action.risk,
            verdict="demande", outcome=outcome, duration_ms=None,
            origin=action.origin, query=action.query_redacted,
            request_id=action.request_id,
        )
    except Exception as e:
        debug_log(f"confirmation outcome not recorded: {e}", "tools")


def announce_settled(action, outcome: str) -> None:
    """Tell every surface showing a question that it is over, so its card
    comes down and says how it ended."""
    try:
        _emit_chat_event("confirm_settled", {
            "request_id": action.request_id, "outcome": outcome,
        })
        cb = _confirmation_callbacks.get("on_confirm_settled")
        if cb is not None:
            cb(action.request_id, outcome)
    except Exception as e:
        debug_log(f"confirmation settle not announced: {e}", "chat_ipc")


def resolve_confirmation(request_id: str, approved: bool) -> str:
    """Settle a waiting question by a deliberate gesture.

    Returns what happened, for the caller to show: ``ok`` (running now),
    ``décliné``, ``occupée`` (a turn is in flight — the card stays up and
    its deadline keeps running, because a decision the user correctly
    made must not vanish without a word), ``arrêt``, or ``inconnue``.

    The lock is taken without blocking. A blocking or timed acquire would
    be a third semantic on a lock that already has two — voice blocks,
    text rejects with ``busy`` — and it would hold a UI thread on a lock
    a reply engine can own for a minute.
    """
    dm = _global_dialogue_memory
    if dm is None or not hasattr(dm, "take_pending_by_id"):
        return "inconnue"

    if is_stop_requested():
        debug_log("confirmation decision arrived during shutdown, ignored", "tools")
        return "arrêt"

    if not approved:
        action = dm.take_pending_by_id(request_id)
        if action is None:
            return "inconnue"
        _settle(action, "décliné")
        announce_settled(action, "décliné")
        debug_log(f"    🙋 declined {action.tool} ({request_id})", "tools")
        return "décliné"

    # Approved. Claim the lock before the question, so a failure to run
    # leaves the card exactly as it was rather than consuming a decision
    # that then goes nowhere.
    if not _chat_query_lock.acquire(blocking=False):
        debug_log("confirmation decision rejected: another query is running", "tools")
        return "occupée"

    action = dm.take_pending_by_id(request_id)
    if action is None:
        _chat_query_lock.release()
        return "inconnue"

    announce_settled(action, "accordé")
    try:
        threading.Thread(
            target=_resume_after_confirmation, args=(action,),
            name="jarvis-confirmation-resume", daemon=True,
        ).start()
    except Exception as e:
        # The worker owns the lock's release. If it never starts, nothing
        # ever releases it and every later query is rejected as busy for
        # the life of the process.
        debug_log(f"confirmation resume thread failed to start: {e}", "tools")
        _chat_query_lock.release()
        _settle(action, "expiré")
        announce_settled(action, "expiré")
        return "arrêt"
    return "ok"


def _resume_after_confirmation(action) -> None:
    """Run the approved call and narrate it, holding the query lock.

    The lock is already held by ``resolve_confirmation``; this thread
    owns it now and releases it when the turn is done.
    """
    from .reply.engine import run_reply_engine
    from .tools.confirmation import Approval

    try:
        with _satellite_she_asked_on(action) as satellite:
            reply = run_reply_engine(
                db=_global_db, cfg=_global_cfg, tts=None,
                text=action.query_redacted, dialogue_memory=_global_dialogue_memory,
                origin=action.origin,
                granted=Approval(
                    request_id=action.request_id, fingerprint=action.fingerprint,
                ),
                granted_action=action, satellite=satellite,
            )
        # Subprocess mode hears this on the bus; bundled mode has no bus, so
        # the desktop wires ``on_confirm_reply`` and the window learns what
        # became of the action it approved.
        _notify_chat(
            "complete", reply,
            callbacks={"on_complete": _confirmation_callbacks.get("on_confirm_reply")},
            use_ipc=True,
        )
        if reply and getattr(action, "origin", None) != "chat":
            _speak_from_worker(reply)
    except Exception as e:
        debug_log(f"confirmation resume failed: {e}", "tools")
    finally:
        _chat_query_lock.release()


def answer_satellite(text: str, language: Optional[str], on_token, turn) -> Optional[str]:
    """Her reply to something said into a satellite (`satellite.spec.md`).

    The same conversation as the microphone and the chat window, so it waits
    its turn as a spoken question does. ``turn`` is asked again whether it is
    wanted once that has come: the device may have hung up while another reply
    was being written, and a question nobody is waiting on is not run.

    These words may be read as the answer to a question of hers. They come
    after one he did not hear, or heard on another device, all the same, so
    such a question is withdrawn first.
    """
    from .reply.engine import run_reply_engine
    from .satellite import SATELLITE_ORIGIN

    with query_lock():
        if is_stop_requested() or not turn.wanted():
            return None
        _withdraw_unheard_question(turn)
        reply = run_reply_engine(
            _global_db, _global_cfg, None, text, _global_dialogue_memory,
            language=language, on_token=on_token, origin=SATELLITE_ORIGIN,
            satellite=turn.controls,
        )
        _note_satellite_question(turn)
        return reply


@contextlib.contextmanager
def _satellite_she_asked_on(action):
    """What the device she asked ``action`` on does when told to, None when
    she asked at the computer.

    A click there approves either, and a photo is still the device's to take.
    The turn that asked is over by then, and he may have stopped it, or the
    device may have slept and come back: it is told on the connection it has
    now.
    """
    asked, asked_by = _satellite_question or (None, None)
    if asked != action.request_id:
        yield None
        return
    its = _global_satellites.conversation_with(asked_by.device) if _global_satellites else None
    if its is None:
        # What it had then answers that it is no longer there.
        yield asked_by.controls
        return
    with its.errand() as controls:
        yield controls


def _waiting_satellite_question():
    """The question she waits for an answer to through a satellite, or None."""
    from .satellite import SATELLITE_ORIGIN

    peek = getattr(_global_dialogue_memory, "peek_pending", None)
    waiting = peek() if callable(peek) else None
    return waiting if waiting is not None and waiting.origin == SATELLITE_ORIGIN else None


def _withdraw_unheard_question(turn) -> None:
    """Close a question asked through a satellite that ``turn`` cannot answer.

    An answer is given by someone who heard the question, to its last word
    and from the device that is now speaking. One that only a click can
    answer is left alone.
    """
    from .tools.confirmation import CHANNEL_PAROLE

    waiting = _waiting_satellite_question()
    if waiting is None or waiting.channel != CHANNEL_PAROLE:
        return
    asked, asked_by = _satellite_question or (None, None)
    if asked == waiting.request_id and asked_by.heard and asked_by.device == turn.device:
        return
    from .reply.engine import expire_waiting_question

    expire_waiting_question(_global_db, _global_dialogue_memory,
                            why="nobody heard it on the satellite now speaking")
    print("  🙋 Her question was never heard: withdrawn", flush=True)


def _note_satellite_question(turn) -> None:
    """Remember which turn asked the question it leaves waiting, if any, and
    tell that turn when his next words may answer it, so that it is said whole."""
    global _satellite_question

    from .satellite import SATELLITE_ORIGIN
    from .tools.confirmation import CHANNEL_PAROLE

    waiting = _waiting_satellite_question()
    if (waiting is not None
            and waiting.raised_at_turn == _global_dialogue_memory.current_turn(SATELLITE_ORIGIN)):
        _satellite_question = (waiting.request_id, turn)
        turn.asks = waiting.channel == CHANNEL_PAROLE


def _try_satellite_voice(voice) -> None:
    """Have her voice say a word to nobody before a satellite needs it.

    That is what loads it (and fetches it, the first time), and what tells
    whether there is one. Otherwise he would wait for it with his first
    question, or learn from a robot that never speaks that it is broken.
    """
    try:
        for _sound in voice.render("Bonjour."):
            pass
    except Exception as e:
        debug_log(f"satellites have no voice: {e!r}", "satellite")
        print(f"  ⚠️ Satellites have no voice, her replies will not be heard on them: {e}", flush=True)


def start_satellites(cfg, listener, tts):
    """The satellite server, open, or None when it is off or cannot open."""
    if not cfg.satellite_enabled:
        return None
    try:
        import dataclasses

        from .output.tts import PiperTTS
        from .satellite.audio import Utterance, voice_detector
        from .satellite.brain import build_brain
        from .satellite.server import SatelliteServer, key_path, read_or_create_key
        from .satellite.session import Session

        # Piper hands over samples; the other engines only play. The one
        # already loaded for the computer serves both.
        voice = tts if isinstance(tts, PiperTTS) and tts.enabled else build_tts_engine(
            dataclasses.replace(cfg, tts_engine="piper", tts_enabled=True))
        brain = build_brain(cfg, listener, voice, answer_satellite)

        def new_session(link, headers, expect_photo):
            return Session(link, brain, Utterance(
                voice_detector(cfg.vad_aggressiveness),
                silence_ms=cfg.endpoint_silence_ms,
                pre_roll_ms=cfg.vad_pre_roll_ms,
                longest_ms=cfg.max_utterance_ms,
            ), headers=headers, expect_photo=expect_photo)

        server = SatelliteServer(
            host=cfg.satellite_host, voice_port=cfg.satellite_voice_port,
            config_port=cfg.satellite_config_port,
            key=read_or_create_key(key_path(cfg)), new_session=new_session,
        )
        server.start()
        listener.satellite_had_the_floor = server.had_the_floor
        threading.Thread(target=_try_satellite_voice, args=(voice,),
                         name="satellite-voice-load", daemon=True).start()
    except Exception as e:
        debug_log(f"satellites not started: {e!r}", "satellite")
        print(f"  ⚠️ Satellites not available: {e}", flush=True)
        return None
    print("📡 Satellites on (giving a device its address: Satellites, in the README)", flush=True)
    return server


def start_dictation(cfg, listener):
    """The hold-to-dictate engine, or None when it is off or fails to start.
    It waits for its hotkey, unless it gives up on this computer
    (`DictationEngine.start`), and is then not announced. It hears with the
    listener's Whisper, and tells the listener of each step of a dictation
    (`dictation.spec.md`)."""
    if not bool(getattr(cfg, "dictation_enabled", True)):
        print("🎙️ Dictation disabled", flush=True)
        return None
    try:
        from .dictation.dictation_engine import DictationEngine
        from .dictation.hotkeys import format_hotkey_display

        dictation = DictationEngine(
            whisper_model_ref=lambda: listener.model,
            whisper_backend_ref=lambda: listener._whisper_backend,
            mlx_repo_ref=lambda: listener._mlx_model_repo,
            hotkey=cfg.dictation_hotkey,
            sample_rate=int(getattr(cfg, "sample_rate", 16000)),
            on_dictation_start=listener.dictation_started,
            on_dictation_processing_start=listener.dictation_processing,
            on_dictation_end=listener.dictation_ended,
            on_microphone_missing=listener.microphone_missed,
            transcribe_lock=listener.transcribe_lock,
            voice_device=getattr(cfg, "voice_device", None),
            filler_removal=getattr(cfg, "dictation_filler_removal", False),
            custom_dictionary=getattr(cfg, "dictation_custom_dictionary", []),
            whisper_language=getattr(cfg, "whisper_language", None),
            cfg=cfg,
            chat_model=cfg.llm_chat_model,
            thinking=getattr(cfg, "dictation_thinking_enabled", False),
        )
        dictation.start()
    except Exception as e:
        debug_log(f"dictation engine init failed: {e}", "dictation")
        print(f"  ⚠ Dictation not available: {e}", flush=True)
        return None
    if dictation._started:
        hotkey_display = format_hotkey_display(cfg.dictation_hotkey)
        print(f"🎙️ Dictation enabled (hold {hotkey_display} to dictate)", flush=True)
    return dictation


def _speak_from_worker(text: str, on_spoken=None) -> bool:
    """Hand a reply to the listener so it, and only it, speaks.

    Returns whether anything took it. False means no engine will ever say
    this, which a caller holding a promise has to act on rather than
    assume away.

    Speaking from this thread would race the listener: it speaks outside
    the lock block, so two ``track_tts_start`` writes and two hot-window
    activations could interleave.
    """
    listener = _global_listener
    if listener is None or not hasattr(listener, "enqueue_reply"):
        debug_log("nothing can speak: no listener", "voice")
        return False
    try:
        return bool(listener.enqueue_reply(text, on_spoken=on_spoken))
    except Exception as e:
        debug_log(f"reply not queued for speaking: {e}", "voice")
        return False


def announce_reminder_failure(row: dict, why: str) -> None:
    """Tell the user a reminder could not be said.

    The ledger alone is a tab nobody has a reason to open, and a promise
    that quietly failed is the thing this subsystem exists to prevent.

    Both routes, like every other surface here: subprocess mode reads the
    stdout bus, bundled mode has no stdout bus and reads the callback.
    One of the two alone is a notification that exists in exactly half
    the builds, and silently not in the other.
    """
    try:
        _emit_chat_event("reminder_failed", {
            "id": row.get("id"),
            "texte": row.get("texte"),
            "due_local": row.get("due_local"),
            "raison": why,
        })
    except Exception as e:
        debug_log(f"reminder failure not announced: {e}", "tools")

    callback = _confirmation_callbacks.get("on_reminder_failed")
    if callback is not None:
        try:
            callback(
                str(row.get("texte") or ""), str(row.get("due_local") or ""), why,
            )
        except Exception as e:
            debug_log(f"reminder failure callback failed: {e}", "tools")


def nudge_reminders() -> None:
    """Wake the scheduler — something closer than a tick was just set."""
    scheduler = _global_reminders
    if scheduler is not None:
        try:
            scheduler.nudge()
        except Exception as e:
            debug_log(f"reminder nudge failed: {e}", "tools")


def announce_routine_trouble(nom: str, pourquoi: str, *, stopped: bool) -> None:
    """Tell the user about a morning that did not work.

    Only the ones that did not. A routine that ran and wrote its page is
    already delivered — the page is the delivery — and a balloon every
    day at 07:00 is a balloon people learn to dismiss without reading.
    These two they would otherwise never learn: it failed, or it has
    stopped trying.

    The name and the reason, and never the write-up. A notification lands
    on a lock screen and in a system log, which is the same reason the
    confirmation one carries the tool name and nothing else.
    """
    try:
        _emit_chat_event("routine_trouble", {
            "nom": nom,
            "raison": pourquoi,
            "arretee": bool(stopped),
        })
    except Exception as e:
        debug_log(f"routine trouble not announced: {e}", "tools")

    # Bundled mode pipes no stdout, so the event above reaches nobody
    # there. Both routes, or the notification silently stops existing in
    # a packaged build — which is the build the user is least able to
    # debug.
    callback = _confirmation_callbacks.get("on_routine_trouble")
    if callback is not None:
        try:
            callback(nom, pourquoi, bool(stopped))
        except Exception as e:
            debug_log(f"routine trouble callback failed: {e}", "tools")


def nudge_routines() -> None:
    """Wake the dispatcher — a routine closer than a tick was just made."""
    dispatcher = _global_routines
    if dispatcher is not None:
        try:
            dispatcher.nudge()
        except Exception as e:
            debug_log(f"routine nudge failed: {e}", "tools")


# How often a finished Claude Code job looks again for a gap between
# replies to deliver its report in.
_DELIVERY_POLL_SEC = 0.25


def deliver_delegation(outcome) -> None:
    """Tell the user what a Claude Code job did, once it has ended.

    Runs on the job's own thread, minutes after the turn that started it,
    so the report has no turn of its own. It waits for the reply in
    flight, like a reminder: the lock is inspected, never taken, and a
    stop question that reply raised about this job is withdrawn. Then it
    joins the conversation (a follow-up can refer to it), reaches both
    buses, and is spoken unless the task was typed. See
    projets/projets.spec.md.
    """
    from .projets.delegation import compose_announcement

    while _chat_query_lock.locked() and not is_stop_requested():
        time.sleep(_DELIVERY_POLL_SEC)
    # The reply it waited for was offered the stop while the job still ran,
    # and may have asked about a job that has ended since.
    withdraw_stop_question()
    if is_stop_requested():
        debug_log("Claude Code report dropped: shutting down", "tools")
        return

    texte = compose_announcement(outcome)
    dm = _global_dialogue_memory
    if dm is not None:
        try:
            dm.add_message("assistant", texte)
        except Exception as e:
            debug_log(f"Claude Code report not added to the conversation: {e}", "tools")

    data = {"projet": outcome.job.projet, "ok": bool(outcome.ok), "texte": texte}
    try:
        _emit_chat_event("delegation_done", data)
    except Exception as e:
        debug_log(f"Claude Code report not sent on the bus: {e}", "chat_ipc")
    # Bundled mode pipes no stdout, so the event above reaches nobody there.
    callback = _confirmation_callbacks.get("on_delegation_done")
    if callback is not None:
        try:
            callback(data)
        except Exception as e:
            debug_log(f"Claude Code report callback failed: {e}", "chat_ipc")

    if getattr(outcome.job, "origin", None) != "chat":
        _speak_from_worker(texte)
    debug_log(f"    🛠️ Claude Code report delivered for {outcome.job.projet}", "tools")


def delegation_changed(job) -> None:
    """A Claude Code job has started or ended.

    Any stop question still waiting was about another job, or about one
    that no longer runs: approved later, it would stop the wrong one.
    """
    withdraw_stop_question()


def withdraw_stop_question() -> None:
    """Close a waiting stopClaudeCode question.

    Called when the job it could be about is no longer the one running:
    approved later, it would stop whatever runs then, a job the user was
    never asked about. Settled as `expiré`, like any question that can no
    longer be answered.
    """
    from .projets.delegation import STOP_TOOL_NAME

    dm = _global_dialogue_memory
    if dm is None or not hasattr(dm, "take_pending_for_tool"):
        return
    action = dm.take_pending_for_tool(STOP_TOOL_NAME)
    if action is None:
        return
    _settle(action, "expiré")
    announce_settled(action, "expiré")
    debug_log(f"    🙋 withdrew {action.tool}: the job it was about has ended", "tools")


def revoke_pending_confirmation() -> None:
    """Drop a waiting question on shutdown.

    A question nobody answered before the machine went down does not come
    back when it comes up: the approval would be given without the
    context that produced it.
    """
    dm = _global_dialogue_memory
    if dm is None or not hasattr(dm, "take_pending"):
        return
    action = dm.take_pending()
    if action is None:
        return
    _settle(action, "expiré")
    announce_settled(action, "expiré")
    debug_log(f"    🙋 revoked {action.tool} on shutdown", "tools")


def set_confirmation_callbacks(*, on_confirm=None, on_confirm_settled=None,
                               on_confirm_reply=None,
                               on_routine_trouble=None,
                               on_reminder_failed=None,
                               on_delegation_done=None) -> None:
    """Wire the desktop app's surfaces in bundled mode."""
    _confirmation_callbacks["on_confirm"] = on_confirm
    _confirmation_callbacks["on_confirm_settled"] = on_confirm_settled
    _confirmation_callbacks["on_confirm_reply"] = on_confirm_reply
    _confirmation_callbacks["on_routine_trouble"] = on_routine_trouble
    _confirmation_callbacks["on_reminder_failed"] = on_reminder_failed
    _confirmation_callbacks["on_delegation_done"] = on_delegation_done


def is_stop_requested() -> bool:
    """Check if a stop has been requested."""
    return _global_stop_requested


def get_dictation_engine():
    """Get the global dictation engine (used by desktop app for history window)."""
    return _global_dictation_engine


def _install_signal_handlers() -> None:
    """Ensure signals like Ctrl+Break trigger clean shutdown."""
    def _raise_keyboard_interrupt(_signum, _frame):
        raise KeyboardInterrupt()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _raise_keyboard_interrupt)
            except Exception:
                pass


def _check_and_update_diary(
    db: Database, cfg, verbose: bool = False, force: bool = False, timeout_sec: Optional[float] = None,
    use_callbacks: bool = False, use_ipc: bool = False,
    stop: Optional[Callable[[], bool]] = is_stop_requested,
) -> None:
    """Check if diary should be updated and perform batch update if needed.

    Args:
        timeout_sec: The pass's budget: the summary is asked with all of it and
                    the knowledge graph gets what the summary leaves. If None,
                    uses cfg.llm_chat_timeout_sec. During shutdown, a shorter
                    one is used to allow graceful quit.
        use_callbacks: If True, uses the global diary update callbacks for UI updates.
        use_ipc: If True, emits diary events to stdout for IPC with desktop app (subprocess mode).
        stop: Ends the knowledge-graph part of the pass early; the summary is
              not interrupted. The periodic passes keep the default, the stop
              request; the shutdown pass, which the stop request is why it
              runs, passes None.
    """
    global _global_dialogue_memory, _diary_update_callbacks

    debug_log(f"diary update check: force={force}, verbose={verbose}", "memory")

    # Helper to safely call callbacks and/or emit IPC events
    def _notify(event_type: str, data):
        # Map event types to callback names
        callback_map = {"chunks": "on_chunks", "status": "on_status", "token": "on_token", "complete": "on_complete"}
        callback_name = callback_map.get(event_type)

        # Call callback if set (bundled mode)
        if use_callbacks and callback_name and _diary_update_callbacks.get(callback_name):
            try:
                _diary_update_callbacks[callback_name](data)
            except Exception:
                pass

        # Emit IPC event (subprocess mode)
        if use_ipc:
            _emit_diary_event(event_type, data)

    if _global_dialogue_memory is None:
        debug_log("diary update skipped: dialogue_memory is None", "memory")
        _notify("complete", False)
        return

    try:
        should_update = force or _global_dialogue_memory.should_update_diary()
        debug_log(f"diary update: should_update={should_update}, force={force}", "memory")

        if should_update:
            # Display-only: get a snapshot of pending chunks to notify the UI.
            # The atomic snapshot for the actual save is captured inside
            # update_diary_from_dialogue_memory via get_pending_chunks_with_snapshot().
            pending_chunks = _global_dialogue_memory.get_pending_chunks()
            debug_log(f"diary update: found {len(pending_chunks)} pending chunks", "memory")

            if not pending_chunks:
                debug_log("diary update skipped: no pending chunks", "memory")
                _notify("complete", False)
                return

            # Notify about chunks and status
            from .reply.engine import as_she_said_it
            _notify("chunks", [as_she_said_it(chunk) for chunk in pending_chunks])
            _notify("status", "Writing diary entry...")

            if verbose:
                try:
                    print("📝 Updating your diary. Please wait… (don't press Ctrl+C again)", file=sys.stderr, flush=True)
                except Exception:
                    pass

            source_app = "stdin" if cfg.use_stdin else "voice"
            effective_timeout = timeout_sec if timeout_sec is not None else cfg.llm_chat_timeout_sec

            # Create token handler that notifies via callback and/or IPC
            # For IPC mode, batch tokens to avoid overwhelming the receiver
            token_buffer = []
            last_flush_time = [time.time()]  # Use list for closure mutability
            TOKEN_FLUSH_INTERVAL = 0.1  # Flush every 100ms

            def on_token_handler(token: str):
                if use_callbacks:
                    # Callbacks can handle individual tokens (same process)
                    _notify("token", token)
                elif use_ipc:
                    # IPC mode: batch tokens to reduce event frequency
                    token_buffer.append(token)
                    now = time.time()
                    if now - last_flush_time[0] >= TOKEN_FLUSH_INTERVAL:
                        if token_buffer:
                            _emit_diary_event("token", "".join(token_buffer))
                            token_buffer.clear()
                        last_flush_time[0] = now

            # Only use token handler if we have callbacks or IPC enabled
            on_token = on_token_handler if (use_callbacks or use_ipc) else None

            summary_id = update_diary_from_dialogue_memory(
                db=db,
                dialogue_memory=_global_dialogue_memory,
                cfg=cfg,
                source_app=source_app,
                voice_debug=cfg.voice_debug,
                timeout_sec=effective_timeout,
                force=force,
                on_token=on_token,
                thinking=getattr(cfg, 'llm_thinking_enabled', False),
                stop=stop,
            )

            # Flush any remaining tokens in IPC mode
            if use_ipc and token_buffer:
                _emit_diary_event("token", "".join(token_buffer))
                token_buffer.clear()

            if summary_id:
                debug_log(f"diary updated from dialogue memory: id={summary_id}", "memory")
                _notify("complete", True)
            else:
                debug_log("diary update from dialogue memory failed", "memory")
                _notify("complete", False)

            if verbose:
                try:
                    if summary_id:
                        print("✅ Diary update finished.", file=sys.stderr, flush=True)
                    else:
                        print("⚠️ Diary update failed. Shutting down anyway.", file=sys.stderr, flush=True)
                except Exception:
                    pass
        else:
            # No update needed
            _notify("complete", False)
    except Exception as e:
        debug_log(f"diary update check error: {e}", "memory")
        _notify("complete", False)


def _save_diary_before_shutdown(db: Database, cfg) -> None:
    """The final diary pass, summary and knowledge graph inside
    ``SHUTDOWN_DIARY_TIMEOUT_SEC`` together.

    The desktop app kills a daemon that has not stopped within its own
    wait, and a kill skips everything after this pass: the speaker, the MCP
    sessions, the database close. The knowledge graph therefore gets what
    the summary leaves of the budget, then a window a stopped periodic pass
    never read gets what is left after that. The summary, which streams
    here, and its embedding keep their own timeouts. The stop request is
    why this pass runs, so it is not one that ends it.
    """
    started = time.monotonic()
    debug_log("performing final diary update (force=True)...", "jarvis")
    print("📝 Updating diary before shutdown...", flush=True)

    # Check dialogue memory status
    if _global_dialogue_memory is None:
        print("⚠️ Dialogue memory is None - nothing to save", flush=True)
    else:
        # Display-only count; actual save uses the atomic snapshot path.
        pending = _global_dialogue_memory.get_pending_chunks()
        print(f"💬 Found {len(pending)} pending conversation chunks", flush=True)

    # Use callbacks if they were set by desktop app (for live UI updates in bundled mode)
    # Use IPC (stdout events) if callbacks not set (subprocess mode)
    use_callbacks = any(_diary_update_callbacks.values())
    use_ipc = not use_callbacks  # Subprocess mode - emit events to stdout
    _check_and_update_diary(
        db, cfg, verbose=True, force=True, timeout_sec=SHUTDOWN_DIARY_TIMEOUT_SEC,
        use_callbacks=use_callbacks, use_ipc=use_ipc, stop=None,
    )
    if _global_dialogue_memory is not None:
        settle_owed_graph_pass(
            db, _global_dialogue_memory, cfg,
            timeout_sec=SHUTDOWN_DIARY_TIMEOUT_SEC - (time.monotonic() - started),
            thinking=getattr(cfg, 'llm_thinking_enabled', False),
        )
    print("✅ Diary update complete", flush=True)
    debug_log("diary update complete", "jarvis")


def _apply_ledger_retention(db) -> None:
    """Enforce the ledger's 90-day window at daemon startup.

    The reminder scheduler keeps the window while it runs, but no
    scheduler exists when reminders are disabled, and the memory
    viewer's Activity tab is read-only. Pruning at startup keeps the
    retention promise for every install.
    """
    try:
        db.prune_actions(90)
    except Exception as e:  # noqa: BLE001
        debug_log(f"startup ledger prune skipped: {e}", "tools")


def _apply_latency_retention(db, cfg) -> None:
    """Keep the latency journal to the user's retention at start-up, and empty
    it when the user has turned it off: switching a recorder off should leave
    nothing of what it recorded."""
    try:
        if not getattr(cfg, "latency_journal_enabled", True):
            db.clear_latency()
        else:
            db.prune_latency(int(getattr(cfg, "latency_journal_days", 30)))
    except Exception as e:  # noqa: BLE001
        debug_log(f"startup latency journal retention skipped: {e}", "jarvis")


def start_face(cfg):
    """The talking face's renderer, started, when the settings ask for one, its
    portrait is a file and the voice is on and is Kyutai, the one engine that
    feeds it; otherwise None (`output/face/face.spec.md`, "Off unless asked for")."""
    if not cfg.face_enabled:
        return None
    if not cfg.tts_enabled or cfg.tts_engine.lower() != "kyutai":
        why = "it follows the Kyutai voice, which is not the one speaking"
    elif not cfg.face_portrait_path or not Path(cfg.face_portrait_path).expanduser().is_file():
        why = "its portrait file was not found"
    else:
        why = None
    if why:
        debug_log(f"face enabled but not started: {why}", "face")
        print(f"  ⚠️ Face not started: {why}", flush=True)
        return None
    from .output.face.client import FaceRenderer

    print("🎭 Starting the talking face...", flush=True)
    face = FaceRenderer(cfg.face_portrait_path, cfg.face_framing)
    face.start()
    return face


def build_tts_engine(cfg, face=None):
    """The speech engine the settings ask for, not yet started.

    One place carries every ``tts_*`` setting (and ``response_language``,
    which picks the Piper voice) to the engine, so a setting that is read,
    shown in the settings window and then not passed on cannot go unnoticed.
    ``face`` is the talking face's renderer, which Kyutai feeds.
    """
    return create_tts_engine(
        engine=cfg.tts_engine,
        enabled=cfg.tts_enabled,
        voice=cfg.tts_voice,
        rate=cfg.tts_rate,
        # Chatterbox parameters
        device=cfg.tts_chatterbox_device,
        audio_prompt_path=cfg.tts_chatterbox_audio_prompt,
        exaggeration=cfg.tts_chatterbox_exaggeration,
        cfg_weight=cfg.tts_chatterbox_cfg_weight,
        # Piper parameters
        piper_model_path=cfg.tts_piper_model_path,
        piper_speaker=cfg.tts_piper_speaker,
        piper_length_scale=cfg.tts_piper_length_scale,
        piper_noise_scale=cfg.tts_piper_noise_scale,
        piper_noise_w=cfg.tts_piper_noise_w,
        piper_sentence_silence=cfg.tts_piper_sentence_silence,
        response_language=cfg.response_language,
        piper_voices=cfg.tts_piper_voices,
        # Kokoro parameters
        kokoro_voice=cfg.tts_kokoro_voice,
        kokoro_lang_code=cfg.tts_kokoro_lang_code,
        kokoro_speed=cfg.tts_kokoro_speed,
        # Kyutai parameters
        kyutai_voice=cfg.tts_kyutai_voice,
        face=face,
    )


def _say(text: str) -> None:
    """A shutdown line printed outside any step, on a console that may already
    be gone: no step is there to contain its failure. A line printed inside a
    step costs at most that step."""
    try:
        print(text, flush=True)
    except Exception:
        pass


def _shutdown_step(name: str, action: Callable[[], object]) -> None:
    """One step of the shutdown, logged, and contained: a step that raises
    costs that step and nothing after it. A second Ctrl+C, which the signal
    handlers raise as KeyboardInterrupt, cuts short the step it lands in."""
    debug_log(f"shutdown: {name}", "jarvis")
    try:
        action()
    except KeyboardInterrupt:
        debug_log(f"shutdown: {name} interrupted", "jarvis")
        _say(f"  ⚠️ Shutdown: {name} interrupted")
    except Exception as e:
        debug_log(f"shutdown: {name} failed: {e!r}", "jarvis")
        _say(f"  ⚠️ Shutdown: {name} failed: {e}")


def _shut_down(db: Database, cfg, *, dictation, voice_thread, tts, face) -> None:
    """Stop what the daemon started and save the diary, every step whatever
    the one before it did (`desktop_app.spec.md`, "Shutdown and the Console").

    The order is the one each step needs: nothing new is started while the
    rest is waited on, the diary pass runs once no reply is writing to the
    dialogue memory, and the database is closed once nothing needs it.
    """
    global _warm_profile_core_listener

    _say("🔄 Daemon shutting down - saving memory...")

    if dictation is not None:
        _shutdown_step("dictation", dictation.stop)

    # Before the speaker dies. The shutdown diary pass can take 45
    # seconds after this and the database outlives both, so a
    # reminder firing in that window would be settled as said with
    # nothing able to say it.
    if _global_reminders is not None:
        _shutdown_step("reminder scheduler", _global_reminders.stop)

    # The dispatcher first, so nothing new is handed over while the
    # runner is being waited on.
    if _global_routines is not None:
        _shutdown_step("routine dispatcher", _global_routines.stop)
    if _global_routine_runner is not None:
        _shutdown_step("routine in flight", _global_routine_runner.stop)

    # Closed before the voice thread and the chat worker are waited
    # on: a turn still in flight must not start a job that outlives
    # the daemon, and a job still running has nobody left to report to.
    def _close_delegations() -> None:
        from .projets.delegation import DELEGATIONS

        DELEGATIONS.close()

    _shutdown_step("Claude Code job", _close_delegations)

    # Before the chat worker is waited on: a satellite's turn holds the same
    # lock, and a device that connected now would find her half gone.
    if _global_satellites is not None:
        _shutdown_step("satellites", _global_satellites.stop)

    if voice_thread is not None:
        def _stop_listener() -> None:
            voice_thread.stop()
            voice_thread.join(timeout=2.0)

        _shutdown_step("voice listener", _stop_listener)

    # A chat worker that started just before the stop request is still
    # inside run_reply_engine, holding the database connection the
    # diary pass below is about to use and the one db.close() will
    # shut. Wait for it, bounded: quitting a moment late beats a
    # closed-handle raise or a diary pass racing its writes.
    _shutdown_step("chat worker", lambda: wait_for_chat_worker(timeout_sec=5.0))

    if _global_skip_shutdown_diary_update:
        debug_log("shutdown diary update skipped by fast stop request", "jarvis")
        _say("⏭️ Skipping diary update before shutdown")
    else:
        _shutdown_step("diary", lambda: _save_diary_before_shutdown(db, cfg))

    if tts is not None:
        _shutdown_step("speech", tts.stop)
    if face is not None:
        _shutdown_step("face", face.stop)

    # Tear down persistent MCP sessions so subprocess-launched
    # children (e.g. chrome-devtools-mcp's Chrome) close cleanly.
    def _close_mcp_sessions() -> None:
        from .tools.external.mcp_runtime import shutdown_runtime

        shutdown_runtime()

    _shutdown_step("MCP sessions", _close_mcp_sessions)

    _shutdown_step("database", db.close)

    # Drop the core write listener so the module registry does not
    # retain a closure pointing at this run's DialogueMemory after
    # shutdown — relevant for tests and any embedder that re-runs the
    # daemon in-process.
    if _warm_profile_core_listener is not None:
        listener = _warm_profile_core_listener

        def _drop_core_listener() -> None:
            from .memory.core import unregister_core_mutation_listener

            unregister_core_mutation_listener(listener)

        _shutdown_step("profile cache listener", _drop_core_listener)
        _warm_profile_core_listener = None

    debug_log("daemon stopped", "jarvis")
    _say("👋 Daemon stopped")


def main() -> None:
    """Main daemon entry point."""
    global _global_dialogue_memory, _global_stop_requested, _global_dictation_engine, _global_listener
    global _warm_profile_core_listener
    global _global_skip_shutdown_diary_update, _STOP_WHEN_IDLE

    # Reset stop flag at start (in case of restart)
    _global_stop_requested = False
    _global_skip_shutdown_diary_update = False
    _STOP_WHEN_IDLE = _StopWhenIdle()

    # Re-arm the persistent MCP runtime: the previous run's teardown
    # latched it, and bundled desktop mode re-runs this function
    # in-process (tray toggle, settings restart, setup wizard).
    from .tools.external.mcp_runtime import reset_shutdown_latch
    reset_shutdown_latch()

    _install_signal_handlers()

    cfg = load_settings()
    db = Database(cfg.db_path, cfg.sqlite_vss_path)
    # Expose cfg + db so the text-chat submission path shares the same store
    # and config as the voice listener (one conversation, one config).
    global _global_cfg, _global_db
    _global_cfg = cfg
    _global_db = db
    _apply_ledger_retention(db)
    _apply_latency_retention(db, cfg)

    debug_log("daemon started", "jarvis")
    debug_log(
        "control lines signed with the desktop app's secret" if CONSOLE_TOKEN
        else "no desktop app secret: control lines unsigned",
        "jarvis",
    )
    print("✓ Daemon started", flush=True)
    print(f"🧠 Using chat model: {cfg.llm_chat_model}", flush=True)
    print(f"🎤 Using whisper model: {cfg.whisper_model}", flush=True)

    # MCP preflight: discover and cache external MCP tools
    mcps = getattr(cfg, "mcps", {}) or {}
    _mcp_discovery_incomplete = False
    if mcps:
        print(f"📡 Discovering MCP tools from {len(mcps)} server(s)...", flush=True)
        try:
            mcp_tools, mcp_errors = initialize_mcp_tools(mcps, verbose=False)
            _mcp_discovery_incomplete = bool(mcp_errors)

            # Group tools by server for display
            tools_by_server: dict = {}
            for tool_name in mcp_tools.keys():
                if "__" in tool_name:
                    server_name = tool_name.split("__")[0]
                    if server_name not in tools_by_server:
                        tools_by_server[server_name] = []
                    tools_by_server[server_name].append(tool_name)

            for server_name in mcps.keys():
                count = len(tools_by_server.get(server_name, []))
                if count > 0:
                    print(f"  ✅ {server_name}: {count} tools available", flush=True)
                elif server_name in mcp_errors:
                    print(f"  ❌ {server_name}: {mcp_errors[server_name]}", flush=True)
                else:
                    print(f"  ⚠️ {server_name}: no tools discovered", flush=True)

            debug_log(f"MCP tools cached: {len(mcp_tools)} total", "mcp")
        except Exception as e:
            debug_log(f"MCP discovery failed: {e}", "mcp")
            print(f"  ⚠️ MCP discovery failed: {e}", flush=True)
            _mcp_discovery_incomplete = True
    else:
        print("📡 No MCP servers configured", flush=True)

    # The user's control surface over what Yuba may do on her own. Written
    # here rather than earlier so the servers' tools are already in the
    # cache and land in the file next to the builtins.
    from .tools.registry import ensure_policy_file
    # `_mcp_discovery_incomplete` is set above when a configured server
    # raised or returned nothing. The file is written once and never
    # rewritten, so writing it now would freeze it without that server's
    # tools for good.
    ensure_policy_file(cfg, discovery_failed=_mcp_discovery_incomplete)

    # A question whose card died with the process that raised it. Swept
    # here rather than in `Database.__init__`, because the memory viewer
    # opens the same file from another process and would close the
    # running daemon's live question on his behalf.
    from .memory.db import close_orphan_questions
    close_orphan_questions(db)

    # Initialize dialogue memory with timeout
    print("💾 Initializing dialogue memory...", flush=True)
    from .reply.prompts.model_variants import dialogue_context_budget

    _global_dialogue_memory = DialogueMemory(
        inactivity_timeout=cfg.dialogue_memory_timeout,
        context_max_chars=dialogue_context_budget(cfg),
    )
    print("✓ Dialogue memory initialized", flush=True)

    # Wire the conversation-scoped profile cache to core writes. When the
    # user says "remember that..." mid-conversation, the cached block is
    # dropped so the very next reply is built with the new fact in the
    # system prompt rather than waiting for a fresh conversation.
    try:
        from .memory.core import register_core_mutation_listener

        # Read the DialogueMemory ref through the module global at fire
        # time, not via closure capture, so a future singleton swap (tests
        # or hot-reload) routes invalidation to the live instance instead
        # of the freed one.
        def _invalidate_wp_on_core_write(*, action, section):
            dm = _global_dialogue_memory
            if dm is None:
                return
            try:
                dm.invalidate_warm_profile()
                debug_log(
                    f"warm profile invalidated by core {action} on {section}",
                    "memory",
                )
            except Exception as exc:
                debug_log(
                    f"warm profile invalidation failed (non-fatal): {exc}",
                    "memory",
                )

        # If a previous run left a listener registered (re-entry without
        # full process restart), drop it before installing the new one so
        # the registry never accumulates stale closures.
        if _warm_profile_core_listener is not None:
            try:
                from .memory.core import unregister_core_mutation_listener
                unregister_core_mutation_listener(_warm_profile_core_listener)
            except Exception:
                pass
        register_core_mutation_listener(_invalidate_wp_on_core_write)
        _warm_profile_core_listener = _invalidate_wp_on_core_write
    except Exception as exc:
        debug_log(
            f"warm profile mutation listener wiring failed (non-fatal): {exc}",
            "memory",
        )

    # Knowledge graph: wipe + re-seed if the on-disk shape predates the
    # User/Directives/World taxonomy. Non-destructive to the diary —
    # users can re-import via the memory viewer.
    try:
        from .memory.graph import GraphMemoryStore
        _graph_store_boot = GraphMemoryStore(cfg.db_path)

        # Hand the user and directives branches over to the core before
        # anything can wipe them: the core is the authority for what the
        # assistant believes about its user, and those two branches no
        # longer reach the prompt. Additive and idempotent, so this is a
        # no-op on every run after the first.
        try:
            from .memory.core import MemoryCore
            from .memory.graph_ops import migrate_graph_branches_into_core
            _migrated = migrate_graph_branches_into_core(
                _graph_store_boot, MemoryCore.for_config(cfg),
            )
            if _migrated:
                print(
                    f"🪨 Moved {_migrated} remembered items into your core files",
                    flush=True,
                )
        except Exception as e:
            debug_log(f"core migration failed (non-fatal): {e}", "memory")

        if _graph_store_boot.migrate_legacy_shape():
            print("🧹 Wiped legacy knowledge graph; re-seeded User / Directives / World branches", flush=True)
            print("   📥 Open the memory viewer and use 'Import from Diary' to repopulate.", flush=True)
        _graph_store_boot.close()
    except Exception as e:
        debug_log(f"graph legacy-shape migration failed (non-fatal): {e}", "memory")

    # Check location detection status
    if cfg.location_enabled:
        location_context = get_location_context(
            config_ip=cfg.location_ip_address,
            auto_detect=cfg.location_auto_detect,
            resolve_cgnat_public_ip=cfg.location_cgnat_resolve_public_ip,
            location_cache_minutes=cfg.location_cache_minutes,
        )
        if location_context == "Location: Unknown":
            print("📍 Location detection not available", flush=True)
            if not is_location_available():
                print("     GeoLite2 database not found. Download from:", flush=True)
                print("     https://www.maxmind.com/en/geolite2/signup", flush=True)
            else:
                print("     Could not detect public IP address.", flush=True)
                print("     Configure 'location_ip_address' in config.json", flush=True)
                print("     or run the setup wizard to configure location.", flush=True)
        else:
            print(f"📍 {location_context}", flush=True)
    else:
        print("📍 Location services disabled", flush=True)

    # Initialize TTS
    print(f"🔊 Initializing TTS engine ({cfg.tts_engine})...", flush=True)
    face = start_face(cfg)
    tts = build_tts_engine(cfg, face=face)
    if tts.enabled:
        tts.start()
        print("✓ TTS engine started", flush=True)
    else:
        print("  TTS disabled", flush=True)

    # Initialize voice listening (only if dependencies available)
    print("🎤 Initializing voice listener (this may take a moment to load Whisper model)...", flush=True)
    voice_thread: Optional[threading.Thread] = None
    voice_thread = VoiceListener(db, cfg, tts, _global_dialogue_memory)
    # So a reply produced on another thread — a click-approved action —
    # can be handed to the listener to speak, rather than spoken from
    # that thread and racing the listener's echo bookkeeping.
    _global_listener = voice_thread
    voice_thread.start()
    print("✓ Voice listener thread started (loading Whisper model in background)", flush=True)

    # Reminders. Its own thread rather than the main loop, which calls
    # the diary pass synchronously and can block for up to 45 seconds —
    # a 09:00 reminder would land anywhere inside that.
    global _global_reminders
    if bool(getattr(cfg, "reminders_enabled", True)):
        from .reminders.scheduler import ReminderScheduler

        _global_reminders = ReminderScheduler(
            db=db, cfg=cfg,
            speak=_speak_from_worker,
            # A reminder never cuts across a reply the user is waiting
            # for. The lock is only inspected, never taken: taking it
            # would give it a third meaning on top of the two it has.
            busy=lambda: _chat_query_lock.locked(),
            announce=announce_reminder_failure,
        )
        _global_reminders.start()
        print("⏰ Reminders on", flush=True)
    else:
        print("⏰ Reminders off", flush=True)

    # Routines. Also its own thread, and deliberately not the reminder
    # scheduler's: that one is the only thing keeping spoken promises,
    # and a bug in this newer and more complicated feature must not be
    # able to stop it.
    global _global_routines, _global_routine_runner
    if bool(getattr(cfg, "routines_enabled", True)):
        from .routines.dispatcher import RoutineDispatcher
        from .routines.runner import RoutineRunner
        from .routines.scope import ensure_routines_file

        ensure_routines_file(cfg)
        _global_routine_runner = RoutineRunner(
            db=db, cfg=cfg, announce=announce_routine_trouble,
        )
        _global_routines = RoutineDispatcher(
            db=db, cfg=cfg, runner=_global_routine_runner,
            announce=announce_routine_trouble,
            # Inspected, never taken. A routine must never make the user
            # wait, which is also why the runner holds nothing.
            busy=lambda: _chat_query_lock.locked(),
        )
        _global_routines.start()
        print("🌅 Routines on", flush=True)
    else:
        print("🌅 Routines off", flush=True)

    # Projets. A Claude Code job ends minutes after the turn that started
    # it, and its report is delivered from the job's own thread. Opening
    # starts fresh, which matters when the desktop restarts the daemon
    # inside its own process.
    from .projets.delegation import DELEGATIONS

    DELEGATIONS.open(deliver_delegation, changed=delegation_changed)
    if str(getattr(cfg, "claude_code_projects_dir", "") or "").strip():
        print("🛠️ Claude Code projects on", flush=True)
    else:
        print("🛠️ Claude Code projects off", flush=True)

    # Satellites. After the listener, whose Whisper they hear with.
    global _global_satellites
    _global_satellites = start_satellites(cfg, voice_thread, tts)
    if not cfg.satellite_enabled:
        print("📡 Satellites off", flush=True)

    # Hold-to-dictate
    dictation = _global_dictation_engine = start_dictation(cfg, voice_thread)

    # Periodic diary update checking
    last_diary_check = time.time()
    diary_check_interval = 60.0

    # Start stdin monitor thread.
    # Two jobs:
    #   1. Windows shutdown signal: CTRL_BREAK_EVENT doesn't work reliably with
    #      CREATE_NO_WINDOW, so we treat stdin EOF / a bare "SHUTDOWN" line as a
    #      stop request (unchanged behaviour).
    #   2. Subprocess chat query-in: the desktop app writes
    #      ``__CHAT_QUERY__:{"text":"..."}`` lines so the chat window can submit
    #      text when the daemon runs as a separate process. Non-chat lines are
    #      ignored so the monitor is a no-op for users who never open the chat.
    def stdin_monitor():
        try:
            # When parent closes our stdin, readline returns empty
            while True:
                line = sys.stdin.readline()
                if not line:  # EOF - stdin closed
                    debug_log("stdin closed, requesting stop", "jarvis")
                    request_stop()
                    break
                stripped = line.strip()
                if stripped == SHUTDOWN_SKIP_DIARY_COMMAND:
                    debug_log("fast shutdown command received, skipping diary update", "jarvis")
                    request_stop(skip_diary_update=True)
                    break
                if stripped == "SHUTDOWN":
                    debug_log("SHUTDOWN command received, requesting stop", "jarvis")
                    request_stop()
                    break
                # New code in the checkout: stop once nothing is in hand.
                if handle_stop_when_idle_stdin_line(stripped):
                    continue
                # Chat query-in, cancel and rewind (subprocess mode).
                if handle_chat_cancel_stdin_line(stripped):
                    continue
                if handle_chat_rewind_stdin_line(stripped):
                    continue
                if stripped.startswith(CHAT_QUERY_IPC_PREFIX):
                    handle_chat_query_stdin_line(stripped)
                # A decision on a waiting confirmation.
                if stripped.startswith(CHAT_DECISION_IPC_PREFIX):
                    handle_chat_decision_stdin_line(stripped)
        except Exception:
            pass  # stdin might not be available

    # Run the monitor on Windows (shutdown signal) and whenever the desktop
    # app explicitly signals it owns our stdin (subprocess chat query-in on
    # any platform). The desktop app sets JARVIS_STDIN_IPC=1 when spawning us
    # so that a bare ``python -m jarvis.main < /dev/null`` (or a systemd unit
    # with StandardInput=null) does NOT start the monitor and immediately exit
    # on EOF. Bundled mode uses a QThread, not a subprocess, so it's skipped.
    _start_stdin_monitor = (
        (sys.platform == "win32" and not getattr(sys, 'frozen', False))
        or (
            not getattr(sys, 'frozen', False)
            and os.environ.get("JARVIS_STDIN_IPC") == "1"
        )
    )
    if _start_stdin_monitor:
        stdin_thread = threading.Thread(target=stdin_monitor, daemon=True)
        stdin_thread.start()

    try:
        # Main daemon loop
        while not _global_stop_requested:
            time.sleep(1.0)
            now = time.time()

            if stop_if_idle(now):
                break

            # Periodically check if diary should be updated
            if now - last_diary_check >= diary_check_interval:
                _check_and_update_diary(db, cfg, verbose=False)
                last_diary_check = now

        # Keep voice thread alive (unless stop requested)
        if voice_thread is not None:
            while voice_thread.is_alive() and not _global_stop_requested:
                time.sleep(0.5)
                _check_and_update_diary(db, cfg, verbose=False)

    except KeyboardInterrupt:
        debug_log("daemon received KeyboardInterrupt", "jarvis")
    finally:
        _shut_down(db, cfg, dictation=dictation, voice_thread=voice_thread, tts=tts, face=face)


if __name__ == "__main__":
    main()
