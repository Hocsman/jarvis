"""🔊 How loud she speaks, set from the device he is speaking through.

The robot here is a stand-in with a volume and nothing else. What crosses the
network to a real client is in ``tests/test_satellite.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply.engine import run_reply_engine
from jarvis.tools import registry
from jarvis.tools.policy import ToolPolicy
from jarvis.tools.registry import offered_builtin_tools, run_tool

from tests.test_engine_tool_carryover_guard import _mock_cfg

pytestmark = pytest.mark.unit


class Robot:
    """The device he is speaking through, as a tool is handed it."""

    def __init__(self, volume=50):
        self._volume = volume
        self.told: list = []

    def volume(self):
        return self._volume

    def set_volume(self, level):
        self._volume = level
        self.told.append(level)


@pytest.fixture(autouse=True)
def he_has_written_no_policy():
    with patch.object(registry, "load_tool_policy", return_value=ToolPolicy.empty()):
        yield


def _ask(robot, **args):
    """One call, through the gate every call goes through."""
    return run_tool(
        db=MagicMock(), cfg=SimpleNamespace(mcps={}, voice_debug=False),
        tool_name="setVolume", tool_args=args, system_prompt="", original_prompt="",
        redacted_text="", origin="robot", satellite=robot,
    )


# ── What he asks for ──────────────────────────────────────────────────


@pytest.mark.parametrize("before, asked, after", [
    (50, "louder", 60), (50, "quieter", 40), (50, "40", 40), (50, "+25", 75), (50, "-5", 45),
    (95, "louder", 100), (50, "150", 100),
])
def test_the_robot_speaks_as_loud_as_he_asked(before, asked, after):
    robot = Robot(before)

    result = _ask(robot, volume=asked)

    assert robot.told == [after]
    assert result.success
    assert result.reply_text.startswith(f"Volume: {after}%, it was {before}%.")


@pytest.mark.parametrize("before, asked", [(50, "0"), (25, "quieter"), (50, "-80")])
def test_she_is_never_turned_down_to_where_he_cannot_hear_her(before, asked):
    """Silenced, she could not tell him that she is, nor be heard answering
    the request that would bring her back."""
    robot = Robot(before)

    result = _ask(robot, volume=asked)

    assert robot.told == [20]
    assert "20%" in result.reply_text


@pytest.mark.parametrize("before, asked, after", [
    (10, "quieter", 10), (10, "5", 10), (10, "15", 15), (10, "louder", 20),
])
def test_asked_for_quieter_she_is_never_made_louder(before, asked, after):
    """His hand can turn a device down further than she does."""
    robot = Robot(before)

    _ask(robot, volume=asked)

    assert robot.volume() == after


@pytest.mark.parametrize("before, asked, limit", [
    (95, "louder", "no louder"), (100, "louder", "no louder"), (50, "150", "no louder"),
    (25, "quieter", "no lower"), (20, "quieter", "no lower"), (50, "0", "no lower"),
    (50, "louder", None), (50, "100", None), (50, "20", None),
])
def test_she_is_told_when_it_goes_no_further(before, asked, limit):
    """Or she would say that it is done to one who hears no difference."""
    said = _ask(Robot(before), volume=asked).reply_text

    assert [words for words in ("no louder", "no lower") if words in said] == ([limit] if limit else [])


@pytest.mark.parametrize("before, asked", [
    (50, "read"), (50, "50"), (50, "+0"), (100, "louder"), (20, "quieter"), (10, "quieter"),
])
def test_a_robot_already_there_is_told_nothing(before, asked):
    """Its firmware writes every level it is given to its flash memory."""
    robot = Robot(before)

    result = _ask(robot, volume=asked)

    assert robot.told == []
    assert result.success and f"{before}%" in result.reply_text


@pytest.mark.parametrize("asked", [40, 40.0, "40%", " 40 % ", "40.0", "-10", -10, " Quieter "])
def test_a_call_is_read_however_the_model_writes_it(asked):
    robot = Robot(50)

    _ask(robot, volume=asked)

    assert robot.told == [40]


def test_zero_is_a_level():
    robot = Robot(50)

    _ask(robot, volume=0)

    assert robot.told == [20]


@pytest.mark.parametrize("args", [
    {}, {"volume": None}, {"volume": ""}, {"volume": "loud"}, {"volume": "set to 40"},
    {"volume": "--10"}, {"volume": True}, {"volume": [40]}, {"volume": {"level": 40}},
    {"volume": float("nan")}, {"volume": float("inf")},
    pytest.param({"volume": "9" * 5000}, id="endless"),
])
def test_a_call_that_cannot_be_read_changes_nothing_and_is_told_how_to_write_it(args):
    """A small model finds the tool and forgets what to ask of it. Told how
    loud she is, it would announce the change he wanted, which never came."""
    robot = Robot(50)

    result = _ask(robot, **args)

    assert robot.told == []
    assert not result.success
    assert "Nothing was changed" in result.error_message and "'louder'" in result.error_message


def test_the_console_says_what_changed(capsys):
    robot = Robot(50)

    _ask(robot, volume="read")
    assert "🔊" not in capsys.readouterr().out

    _ask(robot, volume="louder")
    assert "50% → 60%" in capsys.readouterr().out


# ── When it cannot be done ────────────────────────────────────────────


@pytest.mark.parametrize("which", ["volume", "set_volume"])
def test_a_robot_that_fails_is_not_said_to_have_obeyed(which):
    from jarvis.satellite.controls import ControlFailed

    robot = Robot(50)
    setattr(robot, which, Mock(side_effect=ControlFailed("it did not answer")))

    result = _ask(robot, volume="louder")

    assert not result.success
    assert result.error_message == "The device did not confirm its volume: it did not answer."


def test_a_change_the_robot_does_not_confirm_is_not_announced():
    from jarvis.satellite.controls import ControlFailed

    robot = Robot(50)
    robot.volume = Mock(side_effect=[50, ControlFailed("it did not answer")])

    result = _ask(robot, volume="louder")

    assert robot.told == [60]
    assert not result.success


def test_a_robot_that_says_yes_and_stays_as_it_was_is_found_out():
    robot = Robot(50)
    robot.set_volume = Mock()

    result = _ask(robot, volume="louder")

    assert not result.success
    assert "50%" in result.error_message


def test_with_no_robot_it_says_so_and_does_nothing():
    """A call left over in the conversation, repeated at the computer."""
    result = _ask(None, volume="louder")

    assert not result.success
    assert "device" in result.error_message


# ── Who is shown it ───────────────────────────────────────────────────


def _call(**args):
    return {"message": {"content": "", "tool_calls": [{
        "id": "c1", "type": "function", "function": {"name": "setVolume", "arguments": args}}]}}


def _turn(*said, satellite, cfg=None, plan=(), text="Monte le son", **options):
    """One reply of the real engine, its model scripted. What the model was
    shown on its first turn."""
    shown = []
    replies = iter([*said, {"message": {"content": "Voilà."}}])

    def chat(**kw):
        shown.append(kw)
        return next(replies)

    with patch("jarvis.reply.engine.plan_query", return_value=list(plan)), \
            patch("jarvis.reply.engine.extract_search_params_for_memory", return_value={}), \
            patch("jarvis.reply.engine.chat_with_messages", side_effect=chat), \
            patch("jarvis.memory.core.format_warm_profile_block", return_value=""), \
            patch("jarvis.memory.core.build_core_profile",
                  return_value={"user": "", "directives": ""}), \
            patch("jarvis.memory.graph.GraphMemoryStore"):
        run_reply_engine(
            db=MagicMock(), cfg=cfg or _mock_cfg(), tts=None, text=text,
            dialogue_memory=DialogueMemory(), satellite=satellite, **options)
    return shown[0]


def _names(shown) -> set:
    return {tool["function"]["name"] for tool in shown.get("tools") or []}


@pytest.mark.parametrize("satellite, origin, offered", [
    (Robot(), "robot", True), (None, "robot", False), (None, "voix", False), (None, "chat", False),
], ids=["a robot", "a robot with no volume to set", "the microphone", "the chat window"])
def test_only_a_robot_she_can_turn_up_brings_the_tool(satellite, origin, offered):
    assert ("setVolume" in _names(_turn(satellite=satellite, origin=origin))) is offered


def test_it_is_there_whatever_the_router_makes_of_his_words():
    """« Monte le son » is the plainest way to ask and a small router answers
    it with nothing. So it is not asked: its catalogue is the same from the
    robot as from the computer."""
    read = []

    def router(_model, _system, prompt, **_options):
        read.append(prompt)
        return "none"

    cfg = _mock_cfg()
    cfg.tool_selection_strategy = "llm"
    with patch("jarvis.reply.engine.get_auxiliary_backend", return_value=Mock(direct=router)):
        from_the_robot = _turn(satellite=Robot(), origin="robot", cfg=cfg)
        _turn(satellite=None, origin="voix", cfg=cfg)

    assert "setVolume" in _names(from_the_robot)
    assert "setVolume" not in read[0] and read[0] == read[1]


# ── The robot it acts on ──────────────────────────────────────────────


def test_the_robot_he_is_speaking_through_is_the_one_turned_up():
    robot = Robot(50)

    _turn(_call(volume="louder"), satellite=robot, origin="robot")

    assert robot.told == [60]


def test_so_it_is_when_a_small_models_plan_makes_the_call():
    robot = Robot(50)
    cfg = _mock_cfg()
    cfg.llm_chat_model = cfg.ollama_chat_model = "gemma4:e2b"

    _turn(satellite=robot, origin="robot", cfg=cfg,
          plan=["setVolume volume='louder'", "Reply to the user."])

    assert robot.told == [60]


def test_a_small_models_planner_reads_how_to_write_the_call():
    """It reads the first 120 characters of a description and copies into its
    step what it finds there: a call written out, or the letter a sentence was
    cut at."""
    from jarvis.reply.planner import planner_catalogue

    read = dict(planner_catalogue(registry.generate_tools_json_schema(["setVolume"], {})))["setVolume"]

    assert "volume='louder', 'quieter', 'read' or a number" in read
    assert read.endswith(".")


def test_so_it_is_when_he_asked_to_be_asked_first():
    """`outils.md` may name it under ``## Demande``: his yes, said to the
    robot, turns that robot up."""
    from jarvis.tools.confirmation import Approval, PendingAction

    robot = Robot(50)
    action = PendingAction.create(
        tool="setVolume", args={"volume": "louder"}, risk="lecture", channel="parole",
        origin="robot", query_redacted="Monte le son", raised_at_turn=0, ttl_sec=60)
    policy = ToolPolicy(exact={"setVolume": "demande"}, wildcards={})

    with patch.object(registry, "load_tool_policy", return_value=policy):
        _turn(satellite=robot, origin="robot", granted_action=action, granted=Approval(
            request_id=action.request_id, fingerprint=action.fingerprint))

    assert robot.told == [60]


# ── What it may do without asking ─────────────────────────────────────


def test_no_routine_is_given_it():
    """A routine speaks through the computer, and nobody has just asked."""
    from jarvis.routines.eligibility import POURQUOI_JAMAIS, candidate_tools, refuse_reason

    cfg = SimpleNamespace(mcps={}, claude_code_projects_dir="", agenda_ics_urls=[])

    assert refuse_reason(cfg, "setVolume") == POURQUOI_JAMAIS
    assert "setVolume" not in candidate_tools(cfg)
    assert "setVolume" not in offered_builtin_tools(cfg)
