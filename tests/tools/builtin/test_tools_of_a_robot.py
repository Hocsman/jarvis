"""🤖 The tools that act on the device he is speaking through: when she has
them, and who else is given them.

What each of them does is in its own file.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from jarvis.reply.planner import planner_catalogue
from jarvis.routines.eligibility import POURQUOI_JAMAIS, candidate_tools, refuse_reason
from jarvis.satellite import where_the_user_is
from jarvis.tools import registry
from jarvis.tools.builtin import set_volume, turn_head
from jarvis.tools.policy import ToolPolicy
from jarvis.tools.registry import BUILTIN_TOOLS, offered_builtin_tools, run_tool

from tests.robot_turn import all_it_read, small_model_cfg, tools_shown, turn
from tests.test_engine_tool_carryover_guard import _mock_cfg

pytestmark = pytest.mark.unit

THESE = ["setVolume", "turnHead", "useCamera"]

A_ROBOT = object()


def test_no_other_tool_needs_a_robot():
    assert sorted(name for name, tool in BUILTIN_TOOLS.items() if tool.needs_satellite) == THESE


@pytest.mark.parametrize("satellite, origin, offered", [
    (A_ROBOT, "robot", True), (None, "robot", False), (None, "voix", False), (None, "chat", False),
], ids=["a robot", "a robot that does nothing it is told", "the microphone", "the chat window"])
def test_only_a_robot_that_does_what_it_is_told_brings_them(satellite, origin, offered):
    shown, = turn(satellite=satellite, origin=origin)

    assert tools_shown(shown) & set(THESE) == (set(THESE) if offered else set())


def test_they_are_there_whatever_the_router_makes_of_his_words():
    """« Monte le son » and « c'est quoi, ça ? » are the plainest ways to ask
    and a small router answers them with nothing. So it is not asked: its
    catalogue is the same from the robot as from the computer."""
    read = []

    def router(_model, _system, prompt, **_options):
        read.append(prompt)
        return "none"

    cfg = _mock_cfg()
    cfg.tool_selection_strategy = "llm"
    with patch("jarvis.reply.engine.get_auxiliary_backend", return_value=Mock(direct=router)):
        from_the_robot, = turn(satellite=A_ROBOT, origin="robot", cfg=cfg)
        turn(satellite=None, origin="voix", cfg=cfg)

    assert set(THESE) <= tools_shown(from_the_robot)
    assert not [name for name in THESE if name in read[0]] and read[0] == read[1]


@pytest.mark.parametrize("cfg", [_mock_cfg(), small_model_cfg()], ids=["large model", "small model"])
@pytest.mark.parametrize("satellite, origin, told", [
    (A_ROBOT, "robot", where_the_user_is(can_look=True)),
    (None, "robot", where_the_user_is(can_look=False)),
    (None, "voix", ""), (None, "chat", ""),
], ids=["a robot", "a robot that does nothing it is told", "the microphone", "the chat window"])
def test_she_is_told_that_he_is_before_the_robot(satellite, origin, told, cfg):
    """« C'est quoi, ça ? » is about the computer's screen to a model that
    knows nothing else of where he is, and one told to look needs something to
    look with. The one that plans is told, and so is the one that replies."""
    planned = []

    def planner(**asked):
        planned.append(asked)
        return []

    shown, = turn(satellite=satellite, origin=origin, cfg=cfg, plan=planner)

    assert planned[0]["where"] == told
    assert told in all_it_read(shown)
    assert ("small robot" in all_it_read(shown)) == bool(told)
    assert ("camera" in told) == (satellite is not None)


@pytest.mark.parametrize("name", THESE)
def test_the_planner_reads_how_to_write_the_call(name):
    """It reads the first 120 characters of a description and copies into its
    step what it finds there: a call written out, or the letter a sentence was
    cut at."""
    read = dict(planner_catalogue(registry.generate_tools_json_schema([name], {})))[name]

    (argument, *_) = BUILTIN_TOOLS[name].inputSchema["required"]
    assert f"{argument}='" in read
    assert read.endswith(".")


@pytest.mark.parametrize("name, understands", [
    ("setVolume", set_volume._parse), ("turnHead", turn_head._parse)])
def test_every_word_it_reads_there_is_one_the_tool_takes(name, understands):
    read = dict(planner_catalogue(registry.generate_tools_json_schema([name], {})))[name]

    words = re.findall(r"'([^']+)'", read[read.index("='") + 1:])
    assert len(words) > 2 and all(map(understands, words))


@pytest.mark.parametrize("name", THESE)
def test_with_no_robot_it_says_so(name):
    """A call left over in the conversation, repeated at the computer."""
    policy = ToolPolicy(exact={name: "libre"}, wildcards={})
    with patch.object(registry, "load_tool_policy", return_value=policy):
        result = run_tool(
            db=MagicMock(), cfg=SimpleNamespace(mcps={}, voice_debug=False), tool_name=name,
            tool_args={}, system_prompt="", original_prompt="", redacted_text="",
            origin="voix", satellite=None)

    assert not result.success
    assert "device" in result.error_message


@pytest.mark.parametrize("name", THESE)
def test_no_routine_is_given_it(name):
    """A routine speaks through the computer, and nobody has just asked."""
    cfg = SimpleNamespace(mcps={}, claude_code_projects_dir="", agenda_ics_urls=[])

    assert refuse_reason(cfg, name) == POURQUOI_JAMAIS
    assert name not in candidate_tools(cfg)
    assert name not in offered_builtin_tools(cfg)
