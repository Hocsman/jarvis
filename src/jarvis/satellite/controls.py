"""What a device does when she tells it to: for now, how loud it plays her.

A xiaozhi device carries tools of its own and runs one when it is asked to,
over MCP, on the connection it opened: a JSON-RPC request in an ``mcp``
message, answered in another. Its firmware wants no handshake first, so none
is made.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future, TimeoutError as NoAnswer
from typing import Any, Callable, Dict

from ..debug import debug_log
from . import protocol

# A device answers in about a tenth of a second. He is waiting for her reply
# meanwhile, so one that says nothing is not waited for much longer.
ANSWER_SEC = 3.0


class ControlFailed(Exception):
    """The device did not do it, or did not say that it had."""


class Controls:
    """The tools of one connected device.

    Called from the thread of a turn. ``on_answer`` is called by the thread
    that reads the connection, and ``close`` once there is no connection.
    """

    def __init__(self, session_id: str, send: Callable[[str], None]) -> None:
        self._session_id = session_id
        self._send = send
        self._lock = threading.Lock()
        self._last_number = 0
        self._waiting: Dict[int, Future] = {}
        self._gone = False

    def volume(self) -> int:
        """How loud it plays her voice, 0 to 100."""
        # Everything it knows of itself comes with it, the name of his Wi-Fi
        # included, and only the volume leaves this function.
        try:
            level = json.loads(self._call("self.get_device_status"))["audio_speaker"]["volume"]
        except (ValueError, TypeError, LookupError, RecursionError):
            level = None
        if type(level) is not int:
            raise ControlFailed("it did not say how loud it is")
        return level

    def set_volume(self, level: int) -> None:
        """Have it play her voice at ``level``, 0 to 100."""
        if self._call("self.audio_speaker.set_volume", volume=level) != "true":
            raise ControlFailed("it did not take the volume it was given")

    def _call(self, tool: str, **arguments: Any) -> str:
        """Have the device run ``tool``, and what the tool returned."""
        answer: Future = Future()
        with self._lock:
            if self._gone:
                raise ControlFailed("it is gone")
            self._last_number += 1
            number = self._last_number
            self._waiting[number] = answer
        try:
            self._send(protocol.tool_call(self._session_id, number, tool, arguments))
            said = answer.result(ANSWER_SEC)
        except NoAnswer:
            raise ControlFailed("it did not answer") from None
        finally:
            with self._lock:
                self._waiting.pop(number, None)
        if said.error is not None:
            debug_log(f"satellite: {tool} refused: {said.error[:200]!r}", "satellite")
            raise ControlFailed("it refused")
        return said.text

    def on_answer(self, message: Dict[str, Any]) -> None:
        """An ``mcp`` message. One that answers no call still waiting is ignored."""
        said = protocol.parse_tool_answer(message)
        with self._lock:
            answer = None if said is None else self._waiting.pop(said.number, None)
        if answer is None:
            debug_log("satellite: a tool message nobody waits for, ignored", "satellite")
            return
        answer.set_result(said)

    def close(self) -> None:
        """The device is gone, and so is what it had left to answer."""
        with self._lock:
            self._gone = True
            waiting, self._waiting = self._waiting, {}
        for answer in waiting.values():
            answer.set_exception(ControlFailed("it is gone"))
