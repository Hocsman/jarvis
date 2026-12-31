"""👀 Where the device he is speaking through looks.

The robot here is a stand-in with a head and a camera. What crosses the
network to a real client is in ``tests/test_satellite.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from jarvis.satellite.controls import HEAD_AHEAD, ControlFailed, NotEquipped, Sight
from jarvis.tools import registry
from jarvis.tools.builtin import use_camera
from jarvis.tools.builtin.turn_head import ABOVE, ASIDE, HEAD_DOWN, HEAD_SIDE, HEAD_UP
from jarvis.tools.policy import ToolPolicy
from jarvis.tools.registry import run_tool

from tests.robot_turn import all_it_read, call, small_model_cfg, turn

pytestmark = pytest.mark.unit

# How high a head that looks straight ahead points.
LEVEL = HEAD_AHEAD[1]


class Robot:
    """The device he is speaking through, as a tool is handed it. Its head
    goes no further than ``stops_at`` on either side."""

    def __init__(self, yaw=0, pitch=LEVEL, stops_at=HEAD_SIDE):
        self._at = (yaw, pitch)
        self._stops_at = stops_at
        self.told: list = []

    def head(self):
        return self._at

    def turn_head(self, yaw, pitch):
        self.told.append((yaw, pitch))
        self._at = (max(-self._stops_at, min(self._stops_at, yaw)), pitch)
        return self._at

    def look(self, _count):
        return Sight([f"what is at {self._at}".encode()], self._at)


@pytest.fixture(autouse=True)
def he_lets_her_look():
    policy = ToolPolicy(exact={"useCamera": "libre"}, wildcards={})
    with patch.object(registry, "load_tool_policy", return_value=policy):
        yield


def _ask(robot, **args):
    """One call, through the gate every call goes through."""
    return run_tool(
        db=MagicMock(), cfg=SimpleNamespace(mcps={}, voice_debug=False),
        tool_name="turnHead", tool_args=args, system_prompt="", original_prompt="",
        redacted_text="", origin="robot", satellite=robot,
    )


# ── What he asks for ──────────────────────────────────────────────────


@pytest.mark.parametrize("asked, then", [
    ("left", (-ASIDE, 60)), ("right", (ASIDE, 60)), ("down", (10, HEAD_DOWN)), ("ahead", HEAD_AHEAD),
    ("left 15", (-5, 60)), ("right 30", (40, 60)), ("up 10", (10, 70)), ("down 25", (10, 35)),
])
def test_it_looks_where_he_says(asked, then):
    """Up and down, a head turned to one side stays on that side."""
    robot = Robot(yaw=10, pitch=60)

    result = _ask(robot, direction=asked)

    assert robot.told == [then]
    assert result.success


@pytest.mark.parametrize("asked", ["user", "at the user", "the user's face"])
def test_he_is_straight_ahead_of_it(asked):
    """« Regarde-moi », once it has looked elsewhere."""
    robot = Robot(yaw=45, pitch=60)

    result = _ask(robot, direction=asked)

    assert robot.told == [HEAD_AHEAD]
    assert result.success


def test_looking_up_it_no_longer_looks_level():
    robot = Robot(yaw=10)

    _ask(robot, direction="up")

    assert robot.told == [(10, ABOVE)]


@pytest.mark.parametrize("asked, then", [
    ("user left", (ASIDE, LEVEL)), ("user right", (-ASIDE, LEVEL)), ("user left 15", (15, LEVEL)),
    ("the user's right", (-ASIDE, LEVEL)), ("their left", (ASIDE, LEVEL)), ("my left", (ASIDE, LEVEL)),
    ("user up", (0, ABOVE)),
])
def test_his_own_side_is_the_other_one(asked, then):
    """« Regarde à ma gauche »: it faces him."""
    robot = Robot()

    _ask(robot, direction=asked)

    assert robot.told == [then]


@pytest.mark.parametrize("at, asked, said", [
    (HEAD_AHEAD, "left", f"now looks {ASIDE}° to its left (the user's right)."),
    (HEAD_AHEAD, "right", f"now looks {ASIDE}° to its right (the user's left)."),
    ((-45, LEVEL), "ahead", "now looks straight ahead."),
    (HEAD_AHEAD, "up", f"now looks straight ahead, {ABOVE}° up."),
    ((-45, 20), "down 10", "now looks 45° to its left (the user's right), 10° up."),
])
def test_she_is_told_where_it_looks_now(at, asked, said):
    """The height it rests at goes without saying."""
    assert said in _ask(Robot(*at), direction=asked).reply_text


@pytest.mark.parametrize("at, asked", [
    ((-ASIDE, 20), "left"), ((-ASIDE - 45, 20), "left"), ((ASIDE + 15, 20), "right"), ((0, ABOVE + 35), "up"),
    ((0, HEAD_DOWN), "down"), ((1, LEVEL - 1), "ahead"), ((-ASIDE + 1, 20), "left"), ((0, 20), "left 0"),
    ((-HEAD_SIDE, 20), "left 15"), ((0, HEAD_UP), "up 10"),
])
def test_a_head_already_there_stays_there(at, asked):
    """« Regarde à gauche » never turns back one that looks further left. It
    is sent where it is: it may have got there by itself, and a photo is
    taken from where she sent it."""
    robot = Robot(*at)

    result = _ask(robot, direction=asked)

    assert robot.told == [at]
    assert result.success and "already" in result.reply_text


def test_already_there_she_is_told_how_to_go_further():
    """« Encore », and the same word again would leave it where it is."""
    assert "'left 20'" in _ask(Robot(yaw=-ASIDE), direction="left").reply_text
    assert "'down 20'" not in _ask(Robot(pitch=HEAD_DOWN), direction="down").reply_text


def test_a_few_degrees_are_a_movement():
    robot = Robot()

    result = _ask(robot, direction="left 3")

    assert robot.told == [(-3, LEVEL)]
    assert "already" not in result.reply_text


@pytest.mark.parametrize("at, asked, then", [
    ((-100, 20), "left 60", (-HEAD_SIDE, 20)), ((0, 20), "right 999", (HEAD_SIDE, 20)),
    ((0, 60), "up 60", (0, HEAD_UP)), ((0, 20), "down 60", (0, HEAD_DOWN)),
])
def test_it_goes_as_far_as_it_can_and_says_so(at, asked, then):
    robot = Robot(*at)

    result = _ask(robot, direction=asked)

    assert robot.told == [then]
    assert "no further" in result.reply_text


@pytest.mark.parametrize("asked", [" LEFT ", "left.", "'left'", "to the left", "look left"])
def test_a_plain_word_is_read_however_the_model_writes_it(asked):
    robot = Robot()

    _ask(robot, direction=asked)

    assert robot.told == [(-ASIDE, LEVEL)]


@pytest.mark.parametrize("asked", ["left 15", "left 15°", "left  15 degrees", "15° left", "15 to the left"])
def test_so_is_a_measured_one(asked):
    robot = Robot()

    _ask(robot, direction=asked)

    assert robot.told == [(-15, LEVEL)]


@pytest.mark.parametrize("args", [
    {}, {"direction": None}, {"direction": ""}, {"direction": "behind"}, {"direction": "15"},
    {"direction": "left right"}, {"direction": "left 10 20"}, {"direction": "ahead 20"},
    {"direction": "user 20"}, {"direction": "my"},
    {"direction": "left -15"}, {"direction": ["left"]}, {"direction": {"yaw": -45}},
    {"direction": "leftover"},
    pytest.param({"direction": "left " + "9" * 5000}, id="endless"),
])
def test_a_call_that_cannot_be_read_moves_nothing_and_is_told_how_to_write_it(args):
    robot = Robot()

    result = _ask(robot, **args)

    assert robot.told == []
    assert not result.success
    assert "did not move" in result.error_message and "'left'" in result.error_message


def test_the_console_says_where_it_looks(capsys):
    _ask(Robot(), direction="left")

    assert f"{ASIDE}° to its left" in capsys.readouterr().out


# ── When it cannot be done ────────────────────────────────────────────


@pytest.mark.parametrize("which", ["head", "turn_head"])
def test_a_robot_that_fails_is_not_said_to_have_obeyed(which):
    robot = Robot()
    setattr(robot, which, Mock(side_effect=ControlFailed("it did not answer")))

    result = _ask(robot, direction="left")

    assert not result.success and "it did not answer" in result.error_message
    assert "has none" not in result.error_message


def test_a_robot_whose_head_does_not_turn_is_said_to_have_none_that_does():
    robot = Robot()
    robot.head = Mock(side_effect=NotEquipped("it has nothing that does this"))

    result = _ask(robot, direction="left")

    assert not result.success and "has none that turns" in result.error_message


def test_a_head_that_stays_where_it_was_is_found_out():
    result = _ask(Robot(stops_at=0), direction="left")

    assert not result.success and "stayed" in result.error_message


def test_a_head_held_back_is_said_to_have_stopped_where_it_did():
    result = _ask(Robot(stops_at=25), direction="left")

    assert result.success
    assert "25° to its left" in result.reply_text and "stopped" in result.reply_text


# ── What it sees from there ───────────────────────────────────────────


@pytest.fixture
def eyes(monkeypatch):
    """A model that says of a photo what the photo says."""
    monkeypatch.setattr(use_camera, "get_llm_backend", lambda _cfg: SimpleNamespace(
        direct=lambda *_, images, **__: images[0].decode()))


def test_it_looks_on_one_side_then_the_other(eyes):
    """« Regarde à gauche, puis à droite » : the same question, and another
    photo once the head has turned."""
    *_, last = turn(
        call("turnHead", direction="left"), call("useCamera", question="Que vois-tu ?"),
        call("turnHead", direction="right"), call("useCamera", question="Que vois-tu ?"),
        satellite=Robot(), origin="robot")

    assert f"what is at {(-ASIDE, LEVEL)}" in all_it_read(last)
    assert f"what is at {(ASIDE, LEVEL)}" in all_it_read(last)


def test_so_it_does_when_a_small_models_plan_makes_the_calls(eyes):
    *_, last = turn(
        satellite=Robot(), origin="robot", cfg=small_model_cfg(),
        plan=["turnHead direction='left'", "useCamera question='Que vois-tu ?'",
              "turnHead direction='right'", "useCamera question='Que vois-tu ?'",
              "Reply to the user."])

    assert f"what is at {(-ASIDE, LEVEL)}" in all_it_read(last)
    assert f"what is at {(ASIDE, LEVEL)}" in all_it_read(last)


def test_it_says_no_with_its_head():
    """Left, right, and left again is another movement; left twice is not."""
    robot = Robot()

    turn(*(call("turnHead", direction=side) for side in ("left", "right", "left", "left")),
         satellite=robot, origin="robot")

    assert [yaw for yaw, _pitch in robot.told] == [-ASIDE, ASIDE, -ASIDE]


def test_nothing_else_is_done_again_once_the_head_has_turned():
    """Her voice was turned up already, and asking twice is a loop."""
    robot = Robot()
    robot.volume, robot.set_volume = Mock(return_value=40), Mock()

    turn(call("setVolume", volume="louder"), call("turnHead", direction="left"),
         call("setVolume", volume="louder"), satellite=robot, origin="robot")

    robot.set_volume.assert_called_once()


def test_a_head_that_has_not_turned_sees_nothing_new(eyes):
    robot = Robot()
    robot.look = Mock(side_effect=robot.look)

    turn(call("useCamera", question="Que vois-tu ?"), call("useCamera", question="Que vois-tu ?"),
         satellite=robot, origin="robot")

    assert robot.look.call_count == 1
