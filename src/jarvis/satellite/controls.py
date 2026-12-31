"""What a device does when she tells it to: how loud it plays her, what it
sees and where it looks.

A xiaozhi device carries tools of its own and runs one when it is asked to,
over MCP, on the connection it opened: a JSON-RPC request in an ``mcp``
message, answered in another. Its firmware wants no handshake first: the only
one made is the one that says where a photo goes.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, TimeoutError as NoAnswer
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..debug import debug_log
from . import protocol
from .photos import ExpectPhoto

# A device answers in about a tenth of a second. He is waiting for her reply
# meanwhile, so one that says nothing is not waited for much longer.
ANSWER_SEC = 3.0
# A photo is taken, compressed and posted before the device answers. No other
# photo of a movement is begun once it has taken this long either.
PHOTO_SEC = 10.0
# From one photo of a movement to the next. A device takes about as long.
PHOTO_EVERY_SEC = 1.0

# Straight ahead and a little up, in degrees: at someone's face, for a robot on
# a table.
HEAD_AHEAD = (0, 20)
# A head this close to where it was sent is there.
HEAD_NEAR = 4
# One that has come no closer for this long has stopped. It takes a moment to
# set off, and is asked where it points this often.
HEAD_REST_SEC = 1.0
HEAD_READ_SEC = 0.1
# The longest it is waited for, however it moves. A StackChan's goes from one
# side to the other in little more than a second.
HEAD_TURN_SEC = 6.0

# How a device refuses to run a tool it does not have.
_NO_SUCH_TOOL = "Unknown tool"
_GONE = "it has gone back to sleep or is out of reach"

# It faces the user, whose left is its right.
FACING = {"left": "right", "right": "left"}


def is_near(pose: Tuple[int, int], other: Tuple[int, int]) -> bool:
    """Whether a head sent to one of the two and pointing at the other is there."""
    return max(abs(pose[0] - other[0]), abs(pose[1] - other[1])) <= HEAD_NEAR


def where_it_looks(yaw: int, pitch: int) -> str:
    """Where a head pointing there looks, in words. The height it rests at
    goes without saying."""
    side = "left" if yaw < 0 else "right"
    aside = "straight ahead" if abs(yaw) <= HEAD_NEAR else (
        f"{abs(yaw)}° to its {side} (the user's {FACING[side]})")
    return aside if abs(pitch - HEAD_AHEAD[1]) <= HEAD_NEAR else f"{aside}, {pitch}° up"


class ControlFailed(Exception):
    """The device did not do it, or did not say that it had."""


class NotEquipped(ControlFailed):
    """The device has nothing that does it."""


@dataclass(frozen=True)
class Sight:
    """What a device saw: its photos as JPEG files, the oldest first, and
    where its head pointed, None when it has none or did not say."""

    photos: List[bytes]
    head: Optional[Tuple[int, int]]


class Line:
    """The requests made of one connected device's tools, and its answers.

    ``on_answer`` is called by the thread that reads the connection, and
    ``close`` once there is no connection.
    """

    def __init__(self, session_id: str, send: Callable[[str], None]) -> None:
        self._session_id = session_id
        self._send = send
        self._lock = threading.Lock()
        self._last_number = 0
        self._waiting: Dict[int, Future] = {}
        self._gone = False
        # Whether she has sent its head somewhere since it connected.
        self.head_sent = False

    def call(self, tool: str, within: Optional[float] = None, **arguments: Any) -> str:
        """Have the device run ``tool``, and what the tool returned."""
        return self._ask(tool, partial(protocol.tool_call, tool=tool, arguments=arguments), within)

    def send_photos_to(self, url: str, token: str) -> None:
        self._ask("where photos go", partial(protocol.photo_address, url=url, token=token))

    def _ask(self, what: str, request: Callable[..., str], within: Optional[float] = None) -> str:
        answer: Future = Future()
        with self._lock:
            if self._gone:
                raise ControlFailed(_GONE)
            self._last_number += 1
            number = self._last_number
            self._waiting[number] = answer
        try:
            self._send(request(self._session_id, number))
            said = answer.result(ANSWER_SEC if within is None else within)
        except NoAnswer:
            raise ControlFailed("it did not answer") from None
        finally:
            with self._lock:
                self._waiting.pop(number, None)
        if said.error is not None:
            debug_log(f"satellite: {what} refused: {said.error[:200]!r}", "satellite")
            if _NO_SUCH_TOOL in said.error:
                raise NotEquipped("it has nothing that does this")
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
            answer.set_exception(ControlFailed(_GONE))


class Controls:
    """What she can have a device do, in one turn, from its thread.

    ``off`` is set once nobody waits for that turn any more. ``expect_photo``
    is None when the device can be given no address for its photos.
    """

    def __init__(self, line: Line, off: threading.Event,
                 expect_photo: Optional[ExpectPhoto]) -> None:
        self._line = line
        self._off = off
        self._expect_photo = expect_photo

    def volume(self) -> int:
        """How loud it plays her voice, 0 to 100."""
        # Everything it knows of itself comes with it, the name of his Wi-Fi
        # included, and only the volume leaves this function.
        try:
            level = json.loads(self._line.call("self.get_device_status"))["audio_speaker"]["volume"]
        except (ValueError, TypeError, LookupError, RecursionError):
            level = None
        if type(level) is not int:
            raise ControlFailed("it did not say how loud it is")
        return level

    def set_volume(self, level: int) -> None:
        """Have it play her voice at ``level``, 0 to 100."""
        if self._line.call("self.audio_speaker.set_volume", volume=level) != "true":
            raise ControlFailed("it did not take the volume it was given")

    def look(self, count: int) -> Sight:
        """What it sees, in ``count`` photos one after the other, or in those
        that came when one of the later ones does not."""
        head = self._head_for_a_photo()
        photos: List[bytes] = []
        began = time.monotonic()
        while len(photos) < count and not (photos and time.monotonic() - began > PHOTO_SEC):
            if self._off.wait(began + len(photos) * PHOTO_EVERY_SEC - time.monotonic()):
                break
            try:
                photos.append(self._photo())
            except ControlFailed as e:
                if not photos:
                    raise
                debug_log(f"satellite: photo {len(photos) + 1} of {count} did not come: {e}", "satellite")
                break
        if self._off.is_set():
            # He has interrupted her: what it was seeing then is not looked at.
            raise ControlFailed("he is no longer waiting for it")
        return Sight(photos, head)

    def head(self) -> Tuple[int, int]:
        """Where its head points, in degrees: how far to its own right, below
        zero to its left, and how far up."""
        try:
            angles = json.loads(self._line.call("self.robot.get_head_angles"))
            return round(angles["yaw"]), round(angles["pitch"])
        except (ValueError, TypeError, LookupError, OverflowError, RecursionError):
            raise ControlFailed("it did not say where its head points") from None

    def turn_head(self, yaw: int, pitch: int) -> Tuple[int, int]:
        """Have it point its head there, and where the head points once it has
        come to rest, which may be short of it."""
        if self._line.call("self.robot.set_head_angles", yaw=yaw, pitch=pitch) != "true":
            raise ControlFailed("it did not turn its head")
        self._line.head_sent = True
        # It answers as the head sets off.
        began = since = time.monotonic()
        closest = None
        while True:
            at = self.head()
            now, left = time.monotonic(), abs(at[0] - yaw) + abs(at[1] - pitch)
            if closest is None or left < closest:
                closest, since = left, now
            if is_near(at, (yaw, pitch)) or now - since > HEAD_REST_SEC or now - began > HEAD_TURN_SEC:
                return at
            if self._off.wait(HEAD_READ_SEC):
                raise ControlFailed("he is no longer waiting for it")

    def _head_for_a_photo(self) -> Optional[Tuple[int, int]]:
        """Where its head points as a photo is taken, None when it has none or
        does not say.

        Asleep, a robot looks about, and it wakes looking wherever it had got
        to. Until she has sent its head somewhere, it is made to face him.
        """
        try:
            at = self.head()
            if self._line.head_sent or self._off.is_set() or is_near(at, HEAD_AHEAD):
                return at
            return self.turn_head(*HEAD_AHEAD)
        except ControlFailed as e:
            debug_log(f"satellite: where it looks is not known: {e}", "satellite")
            return None

    def _photo(self) -> bytes:
        if self._expect_photo is None:
            raise ControlFailed("it has no address to post a photo to")
        with self._expect_photo() as expected:
            self._line.send_photos_to(expected.url, expected.token)
            # The question goes with the photo, for an address that answers it.
            self._line.call("self.camera.take_photo", within=PHOTO_SEC, question="")
            if not expected.photo.done():
                raise ControlFailed("its photo did not arrive")
            return expected.photo.result()
