"""📡 Satellites: small voice devices on the local network that speak for her.

A satellite is a microphone, a speaker and a screen with no brain: an M5Stack
StackChan, or any board running the open-source xiaozhi-esp32 firmware. It
sends what it hears to this package and plays what comes back. Hearing,
thinking, remembering and speaking all happen in the daemon, with the same
Whisper model, reply engine and memory as the microphone of the computer.

See ``satellite.spec.md``.
"""

# What set a satellite's turn going, as the reply engine and the action ledger
# record it. Its own word rather than the computer's "voix": a question asked
# through the robot is answered through the robot.
SATELLITE_ORIGIN = "robot"
