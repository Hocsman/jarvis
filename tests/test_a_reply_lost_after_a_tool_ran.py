"""A reply lost after a tool ran.

The provider goes down between the tool and the reply: the message has left,
and all he hears is that she could not answer and that he can ask again. When
he does she must know that it left, or she sends it twice. So the dialogue
memory keeps the turn (`reply/reply.spec.md`, "A Reply Lost After a Tool
Ran"): his request, the call and what it returned, and what she says of a turn
without an answer, followed by a note of what was done. A turn that did
nothing leaves nothing.

The engine, the gate, the tool and the memory are themselves here. The model
is a stand-in: it answers what the test gives it, or cannot be reached.
"""

from __future__ import annotations

import copy
import threading
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from jarvis import daemon
from jarvis.reply import engine
from jarvis.tools import registry
from jarvis.tools.base import Tool
from jarvis.tools.confirmation import GRANTED, Approval
from jarvis.tools.policy import ToolPolicy
from jarvis.tools.types import ToolExecutionResult

from test_a_stop_word_stops_the_whole_reply import _speak_and_wait
from test_a_turn_without_a_reply import (  # noqa: F401
    _her_apology, console, listener, published, voice,
)
from test_elle_entend_pendant_qu_elle_reflechit import WAIT, _settled
from test_hot_window_input import _wait_for_hot_window_active
from test_satellite import Device, Her, house  # noqa: F401

pytestmark = pytest.mark.unit

_REQUEST = "Préviens Vaudric que je serai en retard."
_RETURNED = "Delivered at 18:42."
_DOWN = ConnectionError("the provider cannot be reached")


def _calls(tool, **arguments):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call-{tool}", "type": "function",
         "function": {"name": tool, "arguments": arguments}}]}}


def _says(words):
    return {"message": {"role": "assistant", "content": words}}


_TELLS_VAUDRIC = _calls("sendNote", to="Vaudric")
_UNREADABLE = _says('{"location": "Paris", "daily": [{"temperature_2m_max": 12.4, "wea')


class _Messenger(Tool):
    """Sends a message. *sent* is what has left, and nobody can reach
    *out_of_reach*."""

    name, description = "sendNote", "send a message to someone"
    inputSchema = {"type": "object", "required": ["to"],
                   "properties": {"to": {"type": "string"}}}

    def __init__(self):
        self.sent, self.out_of_reach = [], ()

    def risk_for(self, args):
        return "action"

    def run(self, args, context):
        if args["to"] in self.out_of_reach:
            return ToolExecutionResult(
                success=False, reply_text=None, error_message="the relay is unreachable")
        self.sent.append(args["to"])
        return ToolExecutionResult(success=True, reply_text=_RETURNED)


class _FindsNothing(Tool):
    """The look for another tool, which asks no model here."""

    name, description = "toolSearchTool", "find a tool"
    inputSchema = {"type": "object", "properties": {"query": {"type": "string"}}}

    def risk_for(self, args):
        return "lecture"

    def run(self, args, context):
        return ToolExecutionResult(success=True, reply_text="No additional tools found.")


class _Conversation:
    """His turns with her, one memory for all of them."""

    def __init__(self, cfg, db, memory):
        self.cfg, self.db, self.memory = cfg, db, memory
        self.messenger = _Messenger()
        self.policy = "## Libre\n- sendNote\n- toolSearchTool\n"
        self.plan = []
        # What the model says next, and what each model has been given to read.
        self.lines, self.read, self.planned_on = [], [], []

    def model(self, *, messages, **_options):
        self.read.append(copy.deepcopy(messages))
        line = self.lines.pop(0)
        if line is _DOWN:
            raise _DOWN
        return line

    def planner(self, *, dialogue_context, **_options):
        self.planned_on.append(dialogue_context)
        return self.plan

    def asks(self, words, *lines, origin="voix", **turn):
        """One turn, the model answering *lines* in order."""
        self.lines = list(lines)
        return engine.run_reply_engine(
            self.db, self.cfg, None, words, self.memory, origin=origin, **turn)

    def loses_the_reply(self, words, *lines, **turn):
        """One turn, the provider going down after *lines*."""
        with pytest.raises(ConnectionError) as lost:
            self.asks(words, *lines, _DOWN, **turn)
        assert lost.value is _DOWN

    @property
    def before_his_last_words(self):
        """What the model has read of the conversation, last time it was
        asked: after its instructions and before what he had just said."""
        return self.read[-1][1:-1]


@pytest.fixture
def he(mock_config, db, dialogue_memory):
    """Him, talking to her."""
    mock_config.llm_chat_model = mock_config.ollama_chat_model = "gpt-oss:20b"
    conversation = _Conversation(mock_config, db, dialogue_memory)
    tools = {**registry.BUILTIN_TOOLS, "sendNote": conversation.messenger,
             "toolSearchTool": _FindsNothing()}
    with ExitStack() as stack:
        for stand_in in (
            patch.object(registry, "BUILTIN_TOOLS", tools),
            patch.object(engine, "BUILTIN_TOOLS", tools),
            patch.object(registry, "load_tool_policy",
                         side_effect=lambda _cfg: ToolPolicy.parse(conversation.policy)),
            patch.object(engine, "select_tools", return_value=["sendNote"]),
            patch.object(engine, "plan_query", side_effect=conversation.planner),
            patch.object(engine, "extract_search_params_for_memory", return_value={}),
            patch.object(engine, "digest_loop_for_max_turns", return_value=None),
            patch.object(engine, "chat_with_messages", side_effect=conversation.model),
        ):
            stack.enter_context(stand_in)
        yield conversation


# ── What she knows of it on the next turn ─────────────────────────────


def test_asked_again_she_reads_that_it_was_done(he):
    he.loses_the_reply(_REQUEST, _TELLS_VAUDRIC)

    he.asks(_REQUEST, _says("C'est déjà fait."))

    # Every call has its result, and she speaks last: a history in any other
    # order is one some providers refuse.
    request, call, result, reply = he.before_his_last_words
    assert request == {"role": "user", "content": _REQUEST}
    assert call["tool_calls"][0]["function"] == {
        "name": "sendNote", "arguments": {"to": "Vaudric"}}
    assert result["tool_call_id"] == call["tool_calls"][0]["id"]
    assert result["content"] == _RETURNED
    assert reply["role"] == "assistant"
    assert reply["content"].startswith(engine.NO_ANSWER_REPLY)
    assert "sendNote" in reply["content"]
    assert he.messenger.sent == ["Vaudric"]


@pytest.mark.parametrize("answer, said", [
    pytest.param(None, engine.NO_ANSWER_REPLY, id="nothing comes back"),
    pytest.param(_UNREADABLE, engine.UNREADABLE_ANSWER_REPLY, id="nobody can read it"),
])
def test_an_answer_that_is_none_leaves_as_much(he, answer, said):
    """A timeout, say: the engine gets to the end of the turn, on a sentence
    that says nothing of the message that left."""
    assert he.asks(_REQUEST, _TELLS_VAUDRIC, answer) == said

    he.asks(_REQUEST, _says("C'est déjà fait."))

    request, _call, result, reply = he.before_his_last_words
    assert request["content"] == _REQUEST
    assert result["content"] == _RETURNED
    assert reply["content"].startswith(said) and "sendNote" in reply["content"]


@pytest.mark.parametrize("door", ["a spoken yes", "a click"])
def test_so_is_what_he_had_approved(he, door):
    he.policy = "## Demande\n- sendNote\n"
    he.asks(_REQUEST, _TELLS_VAUDRIC)
    held = he.memory.peek_pending()
    assert he.messenger.sent == []

    if door == "a click":
        assert he.memory.take_pending_by_id(held.request_id) is held
        he.loses_the_reply(held.query_redacted, granted_action=held, granted=Approval(
            request_id=held.request_id, fingerprint=held.fingerprint))
    else:
        with patch.object(engine, "read_approval", return_value=GRANTED):
            he.loses_the_reply("Oui, vas-y.")
    assert he.messenger.sent == ["Vaudric"]

    he.asks("Alors ?", _says("C'est parti à 18 h 42."))

    *_, result, reply = he.before_his_last_words
    assert _RETURNED in result["content"]
    assert reply["role"] == "assistant"
    assert "sendNote" in reply["content"]


def test_so_is_a_step_of_the_plan_run_without_asking_the_model(he):
    """A small model is not asked for the calls its plan spells out."""
    he.cfg.llm_chat_model = he.cfg.ollama_chat_model = "gemma4:e2b"
    he.plan = ["sendNote to='Vaudric'", "Reply to the user."]
    he.loses_the_reply(_REQUEST)
    assert he.messenger.sent == ["Vaudric"]

    he.plan = ["Reply to the user."]
    he.asks(_REQUEST, _says("C'est déjà fait."))

    *_, result, reply = he.before_his_last_words
    assert _RETURNED in result["content"]
    assert "sendNote" in reply["content"]


def test_the_planner_knows_which_part_was_done(he):
    """It reads what was said and not the calls, and a small model's plan is
    carried out with nobody reading it again. Told of the tool alone, it
    takes the whole request for done."""
    both = "Préviens Vaudric et Ines que je serai en retard."
    he.loses_the_reply(both, _TELLS_VAUDRIC)

    he.asks(both, _says("C'est déjà fait pour Vaudric."))

    asked, told = he.planned_on[-1].splitlines()
    assert both in asked
    assert "sendNote" in told and "Vaudric" in told
    assert "Ines" not in told


def test_it_is_known_once_the_call_itself_is_out_of_reach(he):
    """Only the calls of the last turns are carried over. His request, on its
    own, would then read as one nobody has seen to."""
    he.loses_the_reply(_REQUEST, _TELLS_VAUDRIC)
    for name in ("Ines", "Paolo"):
        he.asks(f"Préviens {name}.", _calls("sendNote", to=name), _says("C'est fait."))

    he.asks("Autre chose ?", _says("Non."))

    request, reply, *_ = he.before_his_last_words
    assert request["content"] == _REQUEST
    assert reply["role"] == "assistant"
    assert "sendNote" in reply["content"]


def test_what_did_not_work_is_not_said_to_be_done(he):
    he.messenger.out_of_reach = ("Ines",)
    he.loses_the_reply(
        "Préviens Vaudric et Ines.", _TELLS_VAUDRIC, _calls("sendNote", to="Ines"))
    assert he.messenger.sent == ["Vaudric"]

    reply = he.memory.get_recent_messages()[-1]["content"]

    assert "Vaudric" in reply and "Ines" not in reply


def test_a_failure_before_the_result_is_read_is_no_different(he):
    """The message has left all the same. A call left without its result
    would have the next turns refused."""
    with patch.object(engine, "_result_text_for_model", side_effect=_DOWN):
        with pytest.raises(ConnectionError):
            he.asks(_REQUEST, _TELLS_VAUDRIC)

    he.asks(_REQUEST, _says("C'est déjà fait."))

    request, reply = he.before_his_last_words
    assert request["content"] == _REQUEST
    assert reply["role"] == "assistant"
    assert "sendNote" in reply["content"]


def test_a_long_or_private_argument_is_not_kept_whole(he):
    """The diary keeps what is said."""
    he.loses_the_reply(_REQUEST, _calls(
        "sendNote", to="vaudric@example.com, " + "et tous les autres, " * 200))

    kept = he.memory.get_recent_messages()[-1]["content"]

    assert "vaudric@example.com" not in kept
    assert "sendNote" in kept and len(kept) < 300


def test_the_diary_is_told_what_ran_and_not_what_it_returned(he):
    """What a tool returns can be a page, a screen, somebody's words."""
    he.loses_the_reply(_REQUEST, _TELLS_VAUDRIC)

    told = "\n".join(he.memory.get_pending_chunks())

    assert _REQUEST in told and "sendNote" in told
    assert _RETURNED not in told


# ── What does not change ──────────────────────────────────────────────


_NOTHING_DONE = pytest.mark.parametrize("lines, policy", [
    pytest.param([], None, id="no call"),
    pytest.param([_TELLS_VAUDRIC], "## Jamais\n- sendNote\n", id="a call he forbids"),
    pytest.param([_calls("sendNote", to="Paolo")], None, id="a call that did not work"),
    pytest.param([_calls("inventedTool")], None, id="a tool she does not have"),
    pytest.param([_calls("toolSearchTool", query="messages")], None, id="a look for a tool"),
])


@_NOTHING_DONE
def test_a_failure_with_nothing_done_leaves_the_conversation_as_it_was(he, lines, policy):
    """He has just been told to ask again. Knowing that the call was tried
    and did not work, she would tell him so in place of trying it."""
    he.asks("Bonjour.", _says("Bonjour."))
    before = he.memory.get_recent_turns_with_tools()
    he.policy, he.messenger.out_of_reach = policy or he.policy, ("Paolo",)

    he.loses_the_reply(_REQUEST, *lines)

    assert he.messenger.sent == []
    assert he.memory.get_recent_turns_with_tools() == before


@_NOTHING_DONE
def test_an_answer_that_is_none_with_nothing_done_is_kept_as_she_said_it(he, lines, policy):
    he.policy, he.messenger.out_of_reach = policy or he.policy, ("Paolo",)

    said = he.asks(_REQUEST, *lines, None)

    assert he.memory.get_recent_messages()[-1]["content"] == said == engine.NO_ANSWER_REPLY


def test_what_she_does_say_is_kept_as_she_said_it(he):
    he.asks(_REQUEST, _TELLS_VAUDRIC, _says("C'est fait."))

    assert he.memory.get_recent_messages()[-1]["content"] == "C'est fait."


def test_a_memory_that_cannot_take_it_does_not_hide_the_failure(he, monkeypatch):
    def full(*_args):
        raise RuntimeError("no room left")

    monkeypatch.setattr(he.memory, "add_message", full)

    he.loses_the_reply(_REQUEST, _TELLS_VAUDRIC)


# ── The three places he asks from ─────────────────────────────────────


class _TheComputer:
    """He talks to it, and hears her."""

    def __init__(self, he, request):
        self.listener, self.voice = request.getfixturevalue("listener"), request.getfixturevalue("voice")
        self.of_a_failure = _her_apology(self.listener, self.voice)
        self.listener.state_manager.expire_hot_window()
        # A turn she gets through: the failure to come is not the second in a row.
        self.listener.cfg, self.listener.db = he.cfg, he.db
        self.listener.dialogue_memory = he.memory
        he.cfg.hot_window_enabled, he.cfg.hot_window_seconds = True, WAIT
        he.cfg.tune_enabled = False
        he.lines = [_says("Bonjour.")]
        self.ask("Bonjour")
        self.listener.state_manager.expire_hot_window()

    def ask(self, words):
        self.voice.heard.clear()
        self.listener._hand_over(words)
        assert _settled(self.listener)
        assert _speak_and_wait(self.voice.engine, "")
        return " ".join(self.voice.heard)


class _TheChatWindow:
    """He types, and reads her."""

    of_a_failure = None

    def __init__(self, he, request):
        pass

    def ask(self, words):
        done, answers = threading.Event(), []

        def on_complete(reply):
            answers.append(reply)
            done.set()

        daemon.submit_text_query(words, on_complete=on_complete)
        assert done.wait(WAIT), "she never answered"
        with daemon.query_lock():  # the turn is over once it lets go
            return answers.pop()


class _ARobot:
    """He talks to it across the room, and hears her from it."""

    of_a_failure = "an alert"

    def __init__(self, he, request):
        self.her = Her()
        self.her.answer = daemon.answer_satellite
        self.device = Device(request.getfixturevalue("house")(self.her))

    def ask(self, words):
        self.her.words, self.her.rendered = words, []
        self.device.ask()
        last = self.device.hear_until(
            lambda m: m["type"] == "alert" or (m["type"], m.get("state")) == ("tts", "stop"))
        if last["type"] == "alert":
            return self.of_a_failure
        return " ".join(sentence for sentence, _ in self.her.rendered)


@pytest.fixture(params=[_TheComputer, _TheChatWindow, _ARobot],
                ids=["the computer", "the chat window", "a robot"])
def place(he, request, monkeypatch):
    for name, value in (("_global_cfg", he.cfg), ("_global_db", he.db),
                        ("_global_dialogue_memory", he.memory),
                        ("_global_stop_requested", False)):
        monkeypatch.setattr(daemon, name, value)
    return request.param(he, request)


def test_wherever_he_asks_he_is_told_of_the_failure_and_she_knows_what_she_did(he, place):
    he.lines = [_TELLS_VAUDRIC, _DOWN]
    assert place.ask(_REQUEST) == place.of_a_failure

    he.lines = [_says("C'est déjà fait.")]
    assert place.ask(_REQUEST) == "C'est déjà fait."

    *_, request, _call, result, reply = he.before_his_last_words
    assert request["content"] == _REQUEST
    assert result["content"] == _RETURNED
    assert "sendNote" in reply["content"]
    assert he.messenger.sent == ["Vaudric"]


@pytest.mark.parametrize("place", [_TheComputer], ids=["the computer"], indirect=True)
def test_he_can_answer_the_apology_of_such_a_turn(he, place):
    """Once: a second one in a row opens no window, or a television would
    keep her apologising (`listening/listening.spec.md`)."""
    for he_can in (True, False):
        he.lines = [_TELLS_VAUDRIC, _DOWN]
        assert place.ask(_REQUEST) == place.of_a_failure
        assert _wait_for_hot_window_active(place.listener, timeout=WAIT if he_can else 0.5) == he_can
        place.listener.state_manager.expire_hot_window()
