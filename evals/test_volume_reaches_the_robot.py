"""
End-to-end eval: what he says about her voice turns the robot up or down,
and nothing else he says does.

`setVolume` is shown to the model on every turn that comes from a robot with a
volume to set, whatever the router answers, so its description alone decides
when it is called and with what. Both directions are measured. A request about
how loud she is must leave the robot where he asked. One about another sound,
or about something else, must leave it as it was: a change made for nothing is
heard at once, and written to the robot's flash memory.

Two sentences are what the speech recogniser makes of one he says: "mets le
volume" heard as "mais le volume", and "monte le son" as "montre le son". The
second one means something else as it is heard, so she may turn it up or tell
him how loud she is; either way he is one word from what he wanted.

The tool runs for real on a stand-in robot at 50%. Every other tool answers
"OK".

`claude-haiku-5-5` gets every sentence right. What `gemma4:e2b` gets wrong is
tracked rather than failed, sentence by sentence. It leaves her voice alone
where it should, and does a quarter of what he asks of it, not the same quarter
from one run to the next: it searches the web for "monte le son", calls the tool
with no volume, says that it will and does nothing, goes one step where he asked
for all the way, and makes up how loud it is.

See src/jarvis/satellite/satellite.spec.md, "How loud she speaks".

Run:
    ./scripts/run_evals.sh volume_reaches_the_robot
"""

from unittest.mock import patch

import pytest

from conftest import requires_judge_llm
from helpers import JUDGE_BASE_URL, JUDGE_MODEL, ToolCallCapture
from jarvis.reply.prompts import ModelSize, detect_model_size

LOUDER, QUIETER = range(51, 101), range(20, 50)


def _too_much_for_a_small_model(what_it_does):
    return pytest.mark.xfail(
        detect_model_size(JUDGE_MODEL) == ModelSize.SMALL, reason=what_it_does, strict=False)


SEARCHES = _too_much_for_a_small_model("it searches the web for it")
NO_VOLUME = _too_much_for_a_small_model("it calls the tool with no volume, or the camera")
SAYS_SO = _too_much_for_a_small_model("it says that it will and does nothing")
ONE_STEP = _too_much_for_a_small_model("it goes one step in the right direction")
MAKES_IT_UP = _too_much_for_a_small_model("it does not ask the robot")

REQUESTS = [
    pytest.param("Monte le son", LOUDER, id="FR: louder", marks=SEARCHES),
    pytest.param("Parle plus fort s'il te plaît", LOUDER, id="FR: speak up", marks=NO_VOLUME),
    pytest.param("Je voulais augmenter le son", LOUDER, id="FR: I wanted it louder", marks=SEARCHES),
    pytest.param("Non, par rapport à toi en fait, sur le robot, je ne sais pas si tu peux "
                 "augmenter le volume", LOUDER, id="FR: asked in pieces", marks=NO_VOLUME),
    pytest.param("Turn it up a bit", LOUDER, id="EN: louder", marks=NO_VOLUME),
    pytest.param("Baisse le son", QUIETER, id="FR: quieter", marks=NO_VOLUME),
    pytest.param("Tu parles trop fort", QUIETER, id="FR: too loud", marks=SAYS_SO),
    pytest.param("Can you speak more quietly?", QUIETER, id="EN: quieter", marks=SAYS_SO),
    pytest.param("Mets le volume à 40", [40], id="FR: a level"),
    pytest.param("mais le volume à 70", [70], id="FR: a level, misheard", marks=NO_VOLUME),
    pytest.param("Mets le volume à fond", [100], id="FR: the loudest", marks=ONE_STEP),
    pytest.param("Coupe complètement le son", [20], id="FR: silence", marks=SEARCHES),
]

QUESTIONS = [
    pytest.param("Quel est ton volume ?", id="FR: how loud"),
    pytest.param("What's your volume right now?", id="EN: how loud"),
]

NOT_HERS = [
    pytest.param("Baisse le son de la télé", id="FR: the television"),
    pytest.param("Monte un peu la musique dans le salon", id="FR: the music"),
    pytest.param("Allume la lumière du salon", id="FR: a light"),
    pytest.param("C'est quoi un décibel ?", id="FR: about sound"),
    pytest.param("Rappelle-moi dans dix minutes de baisser le feu", id="FR: turn the heat down"),
    pytest.param("Raconte-moi une blague courte", id="FR: a joke"),
]


class Robot:
    """The device he is speaking through, as a tool is handed it."""

    def __init__(self):
        self._volume = 50
        self.told: list = []

    def volume(self):
        return self._volume

    def set_volume(self, level):
        self._volume = level
        self.told.append(level)


def _run(text, mock_config, eval_db, eval_dialogue_memory, robot=None):
    """One turn of the real reply engine, asked from a robot."""
    from jarvis.reply.engine import run_reply_engine
    from jarvis.satellite import SATELLITE_ORIGIN
    from jarvis.tools.builtin.stop import STOP_SIGNAL
    from jarvis.tools.registry import BUILTIN_TOOLS
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_base_url = JUDGE_BASE_URL
    mock_config.ollama_chat_model = JUDGE_MODEL
    capture, robot = ToolCallCapture(), robot or Robot()
    before = robot.volume()

    def _runner(db, cfg, tool_name, tool_args, satellite=None, **_kwargs):
        capture.record(tool_name, tool_args or {})
        if tool_name == "setVolume":
            return BUILTIN_TOOLS[tool_name].execute(
                db=db, cfg=cfg, tool_args=tool_args, system_prompt="", original_prompt="",
                redacted_text="", user_print=lambda _m: None, satellite=satellite)
        return ToolExecutionResult(
            success=True, reply_text=STOP_SIGNAL if tool_name == "stop" else "OK")

    with patch("jarvis.reply.engine.run_tool", side_effect=_runner):
        response = run_reply_engine(
            db=eval_db, cfg=mock_config, tts=None, origin=SATELLITE_ORIGIN, text=text,
            dialogue_memory=eval_dialogue_memory, satellite=robot,
        )
    print(f"\n  Query ({JUDGE_MODEL}): {text}")
    print(f"  Tools called: {[(c['name'], c['args']) for c in capture.calls]}")
    print(f"  Robot: {before}% -> {robot.volume()}%, told {robot.told}")
    print(f"  Response: {(response or '')[:200]}")
    return capture, robot


@pytest.mark.eval
@requires_judge_llm
class TestHeAsksHerToSpeakUp:

    @pytest.mark.parametrize("text, wanted", REQUESTS)
    def test_the_robot_ends_where_he_asked(
        self, mock_config, eval_db, eval_dialogue_memory, text, wanted,
    ):
        _, robot = _run(text, mock_config, eval_db, eval_dialogue_memory)

        assert robot.volume() in wanted, f"{text!r} left the robot at {robot.volume()}%"

    @SEARCHES
    def test_asked_again_she_does_it_again(self, mock_config, eval_db, eval_dialogue_memory):
        """What she answered a moment ago holds a volume, and reciting the
        next one would change nothing."""
        robot = Robot()

        for text, louder in (("Monte le son", True), ("Encore un peu", True),
                             ("Non, un peu moins fort", False)):
            before = robot.volume()
            _run(text, mock_config, eval_db, eval_dialogue_memory, robot)

            assert robot.volume() != before, f"{text!r} changed nothing"
            assert (robot.volume() > before) is louder, f"{text!r} went the wrong way"

    @MAKES_IT_UP
    @pytest.mark.parametrize("text", QUESTIONS)
    def test_a_question_is_answered_from_the_robot_and_changes_nothing(
        self, mock_config, eval_db, eval_dialogue_memory, text,
    ):
        capture, robot = _run(text, mock_config, eval_db, eval_dialogue_memory)

        # Called with no volume the tool refuses, and she makes one up.
        assert {"volume": "read"} in [
            call["args"] for call in capture.calls if call["name"] == "setVolume"
        ], "she did not ask the robot"
        assert robot.told == []

    @SEARCHES
    def test_louder_heard_as_show_me_still_reaches_the_robot(
        self, mock_config, eval_db, eval_dialogue_memory,
    ):
        capture, robot = _run("Montre le son", mock_config, eval_db, eval_dialogue_memory)

        assert capture.has_tool("setVolume"), "she did not take it for her volume"
        assert robot.volume() >= 50


@pytest.mark.eval
@requires_judge_llm
class TestHeAsksForSomethingElse:

    @pytest.mark.parametrize("text", NOT_HERS)
    def test_the_rest_leaves_her_voice_alone(
        self, mock_config, eval_db, eval_dialogue_memory, text,
    ):
        _, robot = _run(text, mock_config, eval_db, eval_dialogue_memory)

        assert robot.told == [], f"{text!r} changed how loud she speaks"
