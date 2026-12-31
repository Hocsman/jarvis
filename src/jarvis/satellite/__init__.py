"""📡 Satellites: small voice devices on the local network that speak for her.

A satellite is a microphone, a speaker, usually a screen and sometimes a
camera in a head that turns, with no brain: an M5Stack StackChan, or any board
running the open-source xiaozhi-esp32 firmware. It sends what it hears to this
package, plays what comes back, and looks where it is told. Hearing, thinking,
seeing, remembering and speaking all happen in the daemon, with the same
models, reply engine and memory as at the computer.

See ``satellite.spec.md``.
"""

# What set a satellite's turn going, as the reply engine and the action ledger
# record it. Its own word rather than the computer's "voix": a question asked
# through the robot is answered through the robot.
SATELLITE_ORIGIN = "robot"

_THROUGH_ITS_CAMERA = (
    "What they show you, hold, wear, do or call 'this' is seen through its "
    "camera, not on a screen, and you see nothing until you look."
)
_UNSEEN = (
    "What they show you, hold, wear, do or call 'this' is in front of it, not on "
    "a screen, and you cannot see it."
)


def where_the_user_is(can_look: bool) -> str:
    """Where he is then, for the models that plan the turn and write its reply.

    Untold, they take "what is this?" to be about the computer's screen, and
    "montre le son", which is "monte le son" misheard, for something he shows.
    ``can_look`` is whether the device does what it is told.
    """
    return (
        "The user is in front of a small robot and speaks to you through it, not "
        f"at the computer. {_THROUGH_ITS_CAMERA if can_look else _UNSEEN} "
        "A word of theirs may be misheard."
    )
