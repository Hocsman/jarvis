"""setVolume — how loud she speaks on the device he is speaking through.

The volume is the device's: it is read there, changed there and read again, and
what she says of it is what the device says of itself. A device already where
he wants it is told nothing, because its firmware writes every level it is
given to its flash memory.

See src/jarvis/satellite/satellite.spec.md, "How loud she speaks".
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from ...debug import debug_log
from ...satellite.controls import ControlFailed
from ..base import Tool, ToolContext
from ..types import ToolExecutionResult

# Any lower and he could not hear her say how low she is, nor answer the
# request that would bring her back.
QUIETEST = 20
LOUDEST = 100

# The words a call may carry in place of a number, and how far each goes.
_WORDS = {"louder": 10, "quieter": -10, "read": 0}
_NUMBER = re.compile(r"([+-]?)(\d{1,3}(?:\.\d+)?)\s*%?")
_FORMS = "'louder', 'quieter', 'read', a number from 0 to 100, or a change such as '+20'"


def _parse(asked: str) -> Optional[Tuple[bool, int]]:
    """Whether ``asked`` is a change rather than a level, and how much. None
    when it is neither."""
    if asked in _WORDS:
        return True, _WORDS[asked]
    number = _NUMBER.fullmatch(asked)
    if number is None:
        return None
    sign, figure = number.groups()
    return bool(sign), round(float(sign + figure))


class SetVolumeTool(Tool):
    """Turn her voice up or down on the device he is speaking through."""

    needs_satellite = True

    def risk_for(self, args):
        """Changes a device, and is ``lecture`` all the same: he has just
        asked, he hears it at once, the same words undo it, and she is never
        turned down to where he could not hear her. "Do you approve?" at each
        "louder" would cost him more than any level she can take."""
        from ..policy import RISK_READ

        return RISK_READ

    @property
    def name(self) -> str:
        return "setVolume"

    @property
    def description(self) -> str:
        # A small model's planner reads the first line, 120 characters of it
        # at most, and writes its step as the call is written there.
        return (
            "Your own sound, how loud your voice is, never a TV or music: "
            "volume='louder', 'quieter', 'read' or a number.\n"
            "ONLY for how loud you are on the device the user speaks through: "
            "never for the computer or another device."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "volume": {
                    "type": "string",
                    "description": (
                        "'louder' or 'quieter' when the user does not say how "
                        "much, a number from 0 to 100 for the volume they "
                        "name, '+20' or '-20' for a change they measure, "
                        "'read' to only say how loud you are."
                    ),
                },
            },
            "required": ["volume"],
        }

    def run(self, args: Optional[Dict[str, Any]],
            context: ToolContext) -> ToolExecutionResult:
        device = context.satellite
        if device is None:
            return _failed("The user is not speaking through a device whose volume you can set.")

        asked = str((args or {}).get("volume")).strip().lower()
        parsed = _parse(asked)
        if parsed is None:
            return _failed(f"Nothing was changed: `volume` is {_FORMS}.")
        is_change, amount = parsed

        try:
            before = device.volume()
            wanted = before + amount if is_change else amount
            # Turned down by hand further than she goes, a device is not made
            # louder by a request for quieter.
            goal = max(min(QUIETEST, before), min(LOUDEST, wanted))
            now = before
            if goal != before:
                device.set_volume(goal)
                now = device.volume()
                if now == before:
                    raise ControlFailed(f"it stayed at {before}%")
        except ControlFailed as e:
            debug_log(f"    🔊 volume not confirmed: {e}", "tools")
            return _failed(f"The device did not confirm its volume: {e}.")

        debug_log(f"    🔊 volume {before} -> {now}, asked for {asked!r}", "tools")
        said = f"Volume: {now}%."
        if now != before:
            context.user_print(f"🔊 Volume: {before}% → {now}%")
            said = f"Volume: {now}%, it was {before}%."
        if wanted > goal:
            said += " It goes no louder."
        elif wanted < goal:
            said += " It goes no lower, so that the user can still hear you."
        return ToolExecutionResult(success=True, reply_text=said)


def _failed(why: str) -> ToolExecutionResult:
    return ToolExecutionResult(success=False, reply_text=None, error_message=why)
