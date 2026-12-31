"""One reply to someone speaking through a robot: the real engine, its model
scripted."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply.engine import run_reply_engine

from tests.test_engine_tool_carryover_guard import _mock_cfg


def small_model_cfg():
    """The configuration of someone whose chat model is a small one."""
    cfg = _mock_cfg()
    cfg.llm_chat_model = cfg.ollama_chat_model = "gemma4:e2b"
    return cfg


def call(tool, **args) -> dict:
    """The model asks for ``tool``."""
    return {"message": {"content": "", "tool_calls": [{
        "id": "c1", "type": "function", "function": {"name": tool, "arguments": args}}]}}


def turn(*said, satellite, cfg=None, plan=(), text="Vas-y", **options) -> list:
    """What the model was shown each time it was asked. It answers ``said``,
    one after the other, then replies. ``plan`` is the steps planned for it,
    or what stands in for the planner."""
    shown = []
    answers = iter(said)

    def chat(**kw):
        shown.append({**kw, "messages": list(kw["messages"])})
        return next(answers, {"message": {"content": "Voilà."}})

    planner = plan if callable(plan) else (lambda **_asked: list(plan))
    with patch("jarvis.reply.engine.plan_query", side_effect=planner), \
            patch("jarvis.reply.engine.extract_search_params_for_memory", return_value={}), \
            patch("jarvis.reply.engine.chat_with_messages", side_effect=chat), \
            patch("jarvis.memory.core.format_warm_profile_block", return_value=""), \
            patch("jarvis.memory.core.build_core_profile",
                  return_value={"user": "", "directives": ""}), \
            patch("jarvis.memory.graph.GraphMemoryStore"):
        run_reply_engine(
            db=MagicMock(), cfg=cfg or _mock_cfg(), tts=None, text=text,
            dialogue_memory=DialogueMemory(), satellite=satellite, **options)
    return shown


def tools_shown(shown) -> set:
    return {tool["function"]["name"] for tool in shown.get("tools") or []}


def all_it_read(shown) -> str:
    return "\n".join(str(message.get("content")) for message in shown["messages"])
