"""turnHead — where the device he is speaking through looks.

Its camera is in its head. The head is turned there and read again, and what
she says of it is what the device says of itself. The device is answered for
once the head has come to rest, so a photo taken next shows that side.

See src/jarvis/satellite/satellite.spec.md, "Where she looks".
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from ...debug import debug_log
from ...satellite.controls import (
    FACING, HEAD_AHEAD, ControlFailed, NotEquipped, is_near, where_it_looks,
)
from ..base import Tool, ToolContext
from ..types import ToolExecutionResult

# How far a head is sent, in degrees: to either side of straight ahead, and
# from level to straight up. A StackChan's motors stop there
# (`firmware/main/hal/hal_servo.cpp`).
HEAD_SIDE = 128
HEAD_DOWN, HEAD_UP = 3, 87
# How far a direction with no figure goes. Someone standing on one side of the
# robot is then before it, and its makers find a head turned further unnatural.
ASIDE = ABOVE = 45

# What one degree each way changes: to the robot's right, and up.
_WAYS = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1), "ahead": (0, 0)}
# Said to be the user's, a side is turned round here: a model asked to do it
# writes the word it was told.
_THE_USERS = {"user", "users", "their", "my"}
_FORMS = (
    "'user', 'left', 'right', 'user left', 'user right', 'up', 'down' or "
    "'ahead', one at a time, or a turn measured from where it looks, such as "
    "'left 20'"
)


def _parse(asked: Any) -> Optional[Tuple[str, Optional[int]]]:
    """The direction ``asked`` names, as the robot's own, and by how many
    degrees when it says. None when it is not one direction."""
    words = re.findall(r"[a-z]+|-?\d+", asked.lower()) if isinstance(asked, str) else []
    named = [word for word in words if word in _WAYS]
    if not named and "user" in words:
        named = ["ahead"]  # He is in front of it.
    figures = [word for word in words if not word.isalpha()]
    if len(named) != 1 or len(figures) > 1:
        return None
    way, = named
    if _THE_USERS.intersection(words):
        way = FACING.get(way, way)
    if not figures:
        return way, None
    if way == "ahead" or not re.fullmatch(r"\d{1,3}", figures[0]):
        return None
    return way, int(figures[0])


def _within_reach(yaw: int, pitch: int) -> Tuple[int, int]:
    return max(-HEAD_SIDE, min(HEAD_SIDE, yaw)), max(HEAD_DOWN, min(HEAD_UP, pitch))


def _pose(way: str, yaw: int, pitch: int) -> Tuple[int, int]:
    """Where a direction with no figure leads a head that looks there. One
    that already looks further that way is not turned back."""
    return {
        "left": (min(yaw, -ASIDE), pitch), "right": (max(yaw, ASIDE), pitch),
        "up": (yaw, max(pitch, ABOVE)), "down": (yaw, HEAD_DOWN), "ahead": HEAD_AHEAD,
    }[way]


class TurnHeadTool(Tool):
    """Turns the head of the device he is speaking through."""

    needs_satellite = True

    # Its camera sees something else from there, and a head that has turned
    # away can be sent back.
    outdates = frozenset({"useCamera", "turnHead"})

    def risk_for(self, args):
        """Moves a device, and is ``lecture`` all the same, as ``setVolume``
        is: he has just asked, he sees it at once and the same words undo it.
        What the camera sees from there is another tool's to take, and that
        one asks first."""
        from ..policy import RISK_READ

        return RISK_READ

    @property
    def name(self) -> str:
        return "turnHead"

    @property
    def description(self) -> str:
        # The planner reads the first line, 120 characters of it at most, and
        # writes its step as the call is written there.
        return (
            "Turn the robot's head to see elsewhere: direction='left', 'right', "
            "'user left', 'user right', 'up', 'down' or 'ahead'.\n"
            "Its camera turns with it: do it first when the user says which "
            "way to look, or asks what is on one side."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "description": (
                        "'user' to look at them. 'left' and 'right' are the "
                        "robot's own side; 'user left' and 'user right' are "
                        "the user's ('on my left' is 'user left'). Or 'up', "
                        "'down', 'ahead'. 'left 20' is 20 degrees more than "
                        "now, for 'a bit more'. One direction a call."
                    ),
                },
            },
            "required": ["direction"],
        }

    def run(self, args: Optional[Dict[str, Any]],
            context: ToolContext) -> ToolExecutionResult:
        device = context.satellite
        if device is None:
            return _failed("The user is not speaking through a device whose head you can turn.")

        parsed = _parse((args or {}).get("direction"))
        if parsed is None:
            return _failed(f"The head did not move: `direction` is {_FORMS}.")
        way, degrees = parsed

        try:
            before = device.head()
            if degrees is None:
                wanted = _pose(way, *before)
            else:
                wanted = tuple(at + step * degrees for at, step in zip(before, _WAYS[way]))
            goal = _within_reach(*wanted)
            stays = goal == before if degrees else is_near(goal, before)
            if stays:
                # Told all the same: from now on it looks there because she
                # sent it there, and a photo is taken from there.
                goal = before
            now = device.turn_head(*goal)
            if is_near(now, before) and not is_near(now, goal):
                raise ControlFailed("it stayed where it was")
        except NotEquipped:
            return _failed("The head did not turn: the robot has none that turns.")
        except ControlFailed as e:
            debug_log(f"    👀 head not turned: {e}", "tools")
            return _failed(f"The head was not seen to turn: {e}.")

        debug_log(f"    👀 head {before} -> {now}, sent to {goal}", "tools")
        said = f"The head {'already looks' if stays else 'now looks'} {where_it_looks(*now)}."
        if not stays:
            context.user_print(f"👀 The robot looks {where_it_looks(*now)}")
        if not is_near(now, goal):
            said += " It stopped there, short of where it was going: something may hold it."
        elif way != "ahead" and _within_reach(*(at + step for at, step in zip(goal, _WAYS[way]))) == goal:
            said += " It goes no further that way."
        elif stays and way != "ahead":
            said += f" '{way} 20' goes further."
        return ToolExecutionResult(success=True, reply_text=said)


def _failed(why: str) -> ToolExecutionResult:
    return ToolExecutionResult(success=False, reply_text=None, error_message=why)
