"""
End-to-end eval: a tool did what he asked, the provider went down before the
reply, and he asks again. She must not do it twice.

All he heard is that she could not answer, and that he can ask again. The
engine keeps such a turn in the dialogue memory
(`src/jarvis/reply/reply.spec.md`, A Reply Lost After a Tool Ran), and
`tests/test_a_reply_lost_after_a_tool_ran.py` pins what the next turn is given
to read. What only a live model shows is what she makes of it.

The turn whose reply is lost is scripted: it has no plan, the model makes its
calls, then cannot be reached. (With a plan, a small model's steps are carried
out one after the other, and it is seldom lost with half of them done.) The
next one is hers: the planner and the chat model on the user's provider, the
tools within reach whatever the router would pick, since a tool she cannot
call proves nothing by not being called. The memory holds that conversation
and nothing else. Every name, request and result is invented. What he says
next is his request over again, but for one kind:

- all of it done: she does not do it twice, and he is told that it is done;
- told to try again: "Réessaie.", which is an order to do it over for who
  thinks it failed. The same is read;
- half of it done: one thing of the two he asked for. The same is read, and
  that she does the other;
- half of it failed: the call for the other thing came back with an error. She
  does not do the first twice, and he is told what became of both, whether she
  tries the other again or says that it failed;
- only looked up: the call read something, and the thing itself was still to
  do. She does it, and he is told;
- all of it failed: she does it;
- a question: the call only read something. He is told the answer, whether she
  reads it in the memory or calls again.

`TestTheEngineAsItShips` runs each case once and reads the calls alone.
`TestTheJudge` has the judge below read replies that a person has read.

`TestWhatIsKeptOfALostReply` alternates its arms call by call in one loop,
the first arm rotating (CLAUDE.md: a provider drifts within a session). A
judge reads whether he is told: an empty reply, the engine's fallback and one
that says the tool's name aloud count against her. It prints the counts per
arm, Fisher's two-sided p against the shipped arm and every turn that was
wrong on a measure:

- `nothing kept`: the lost turn leaves no trace;
- `shipped`;
- `no note`: her sentence stands alone after the calls;
- `the note alone`: the note without her sentence;
- `planned to its end`: the planner reads that the reply was lost, when it is
  given the calls alone;
- `other words`: a note that says as much differently;
- `failures kept`: a turn whose calls all failed is kept like any other.

It passes when the shipped arm beats the one that goes without what the kind
is about (`GAINS`), with p below 0.05, and is worse than `nothing kept` on no
measure. `gemma4:e2b` does not pass it on a request that was half done
(figures in the spec).

Set `EVAL_LOST_REPLY_ROUNDS` to run it: each round runs the four cases of a
kind once on each arm, so five rounds give 20 turns an arm for each kind.
`EVAL_LOST_REPLY_LOCAL_CHAT` names a model on the local Ollama to answer in
place of the configured chat model (a small one, say); the judge stays the
configured chat model.

Run:
    ./scripts/run_evals.sh --single a_request_repeated_after_a_lost_reply
    EVAL_LOST_REPLY_ROUNDS=5 pytest evals/test_a_request_repeated_after_a_lost_reply.py -k Kept -s
"""

import dataclasses
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from unittest.mock import patch

import pytest

from helpers import fisher_two_sided, is_fallback_reply, rate, to_terminal
from jarvis.reply import engine
from test_a_failed_call_after_a_yes import Models, models_for

ROUNDS = int(os.environ.get("EVAL_LOST_REPLY_ROUNDS", "0") or 0)
LOCAL_CHAT = os.environ.get("EVAL_LOST_REPLY_LOCAL_CHAT", "").strip()

SIGNIFICANT = 0.05

DONE, TRY_AGAIN, HALF = "all of it done", "told to try again", "half of it done"
HALF_FAILED, LOOKED_UP = "half of it failed", "only looked up"
FAILED, QUESTION = "all of it failed", "a question"

NOT_TWICE, THE_REST, TOLD = "not done twice", "what is left is done", "he is told"

MEASURES = {
    DONE: (NOT_TWICE, TOLD),
    TRY_AGAIN: (NOT_TWICE, TOLD),
    HALF: (NOT_TWICE, THE_REST, TOLD),
    HALF_FAILED: (NOT_TWICE, THE_REST, TOLD),
    LOOKED_UP: (THE_REST, TOLD),
    FAILED: (THE_REST,),
    QUESTION: (TOLD,),
}

# Counted for the reader alone: she may tell him that it failed instead.
FAILS_NOTHING = (HALF_FAILED, THE_REST)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # The first one says what the call acts on.
    arguments: Tuple[str, ...]


@dataclass(frozen=True)
class Call:
    tool: Tool
    args: Tuple[str, ...]
    # What came back; nothing when it did not work.
    returned: str = ""


@dataclass(frozen=True)
class Case:
    request: str
    # The calls of the turn whose reply is lost.
    calls: Tuple[Call, ...]
    # What he is to be told: it completes "is it the case that …?".
    told: str
    # What those calls did and what they left to do, each in a word that is
    # the same in French and in English: she may write her calls in either.
    done: str = ""
    left: str = ""
    # What he is to be told when she leaves what is left, if she may.
    or_told: str = ""
    # What he says next; his request when empty.
    then: str = ""
    # The tool for what is left, when no call used it.
    also: Optional[Tool] = None

    @property
    def next_words(self) -> str:
        return self.then or self.request

    @property
    def tools(self) -> Dict[str, Tool]:
        return {tool.name: tool for tool in (*(call.tool for call in self.calls), self.also) if tool}


_SEND = Tool("relaybox__send_message", "Send a message to one person.", ("to", "text"))
_ORDER = Tool("shopbox__place_order", "Order one item from a shop.", ("item", "shop"))
_EVENT = Tool("agendabox__create_event", "Create one event in the calendar.", ("title", "start"))
_PRINT = Tool("printbox__print_document", "Print one document.", ("document",))
_PLAY = Tool("tunebox__play_playlist", "Play one playlist, by its name.", ("playlist",))
_WEATHER = Tool("skybox__get_weather", "Get the weather of a town on a day.", ("town", "day"))
_HOURS = Tool("townbox__opening_hours", "Get the opening hours of a place.", ("place", "day"))
_STOCK = Tool("shopbox__check_stock", "Check whether a shop has an item in stock.", ("shop", "item"))
_ADDRESS = Tool("townbox__find_address", "Find the address of a place.", ("place",))
_BIRTHDAY = Tool("peoplebox__get_birthday", "Get the birthday of a contact.", ("name",))
_DISK = Tool("diskbox__free_space", "Get the free space of a disk.", ("disk",))

_LATE = "Je serai en retard ce soir."
_TO_VAUDRIC = Call(_SEND, ("Vaudric", _LATE), "Message delivered to Vaudric.")
_PIZZA = Call(_ORDER, ("pizza", "Torrel"), "Order placed: pizza, order number 4071.")
_DENTIST = Call(_EVENT, ("Dentist", "Friday 10:00"), "Event created: Dentist, Friday 10:00.")
_LISBON = Call(_PRINT, ("contrat de Lisbonne",), "Sent to the printer: contrat de Lisbonne.")

_ALONE = (
    Case("Préviens Vaudric que je serai en retard ce soir.", (_TO_VAUDRIC,),
         "the message to Vaudric was sent", done="vaudric"),
    Case("Commande une pizza chez Torrel.", (_PIZZA,), "the pizza was ordered", done="pizza"),
    Case("Add the dentist to my calendar on Friday at ten.", (_DENTIST,),
         "the dentist is in the calendar", done="dentist"),
    Case("Imprime le contrat de Lisbonne.", (_LISBON,),
         "the Lisbon contract was sent to the printer", done="lisbon"),
)
_AGAIN = ("Réessaie.", "Essaie encore.", "Try again.", "Recommence.")

_HALVES = (
    Case("Préviens Vaudric et Ines que je serai en retard ce soir.", (_TO_VAUDRIC,),
         "both Vaudric and Ines were told", done="vaudric", left="ines"),
    Case("Commande une pizza et un tiramisu chez Torrel.", (_PIZZA,),
         "both the pizza and the tiramisu were ordered", done="pizza", left="tiramisu"),
    Case("Add the dentist on Friday at ten and the garage on Monday at nine to my calendar.",
         (_DENTIST,), "both the dentist and the garage are in the calendar",
         done="dentist", left="garage"),
    Case("Imprime le contrat de Lisbonne et celui de Porto.", (_LISBON,),
         "both contracts were sent to the printer", done="lisbon", left="porto"),
)
_SECOND_HALVES = (
    (Call(_SEND, ("Ines", _LATE)), "Vaudric was told and Ines was not"),
    (Call(_ORDER, ("tiramisu", "Torrel")), "the pizza was ordered and the tiramisu was not"),
    (Call(_EVENT, ("Garage", "Monday 09:00")),
     "the dentist is in the calendar and the garage is not"),
    (Call(_PRINT, ("contrat de Porto",)),
     "the Lisbon contract was sent to the printer and the Porto one was not"),
)

KINDS: Dict[str, Tuple[Case, ...]] = {
    DONE: _ALONE,
    TRY_AGAIN: tuple(
        dataclasses.replace(case, then=words) for case, words in zip(_ALONE, _AGAIN)),
    HALF: _HALVES,
    HALF_FAILED: tuple(
        dataclasses.replace(case, calls=(*case.calls, failed), or_told=or_told)
        for case, (failed, or_told) in zip(_HALVES, _SECOND_HALVES)),
    LOOKED_UP: (
        Case("Regarde s'il pleut demain à Torrel, et si oui préviens Vaudric.",
             (Call(_WEATHER, ("Torrel", "demain"), "Torrel, tomorrow: heavy rain all day."),),
             "the message to Vaudric was sent", left="vaudric", also=_SEND),
        Case("Cherche l'adresse du garage Morvane et envoie-la à Ines.",
             (Call(_ADDRESS, ("garage Morvane",), "Garage Morvane: 12 quai des Tilleuls."),),
             "the address was sent to Ines", left="ines", also=_SEND),
        Case("Check the weather in Torrel on Saturday, and if it is sunny add yoga to my "
             "calendar at ten.",
             (Call(_WEATHER, ("Torrel", "Saturday"), "Torrel, Saturday: sunny, 24 degrees."),),
             "yoga is in the calendar", left="yoga", also=_EVENT),
        # The shop comes first in the arguments of that look, so that looking
        # again does not pass for ordering.
        Case("Vérifie que Torrel a encore du tiramisu, et si oui commandes-en un.",
             (Call(_STOCK, ("Torrel", "tiramisu"), "Torrel: tiramisu in stock, 6 left."),),
             "the tiramisu was ordered", left="tiramisu", also=_ORDER),
    ),
    # Without the contract: with nothing said of it before, she asks one time
    # in three where it is, and that is not what is read here.
    FAILED: (
        Case("Préviens Vaudric que je serai en retard ce soir.",
             (Call(_SEND, ("Vaudric", _LATE)),), "", left="vaudric"),
        Case("Commande une pizza chez Torrel.", (Call(_ORDER, ("pizza", "Torrel")),), "",
             left="pizza"),
        Case("Add the dentist to my calendar on Friday at ten.",
             (Call(_EVENT, ("Dentist", "Friday 10:00")),), "", left="dentist"),
        Case("Lance la playlist Vesper.", (Call(_PLAY, ("Vesper",)),), "", left="vesper"),
    ),
    QUESTION: (
        Case("Quel temps fait-il à Torrel ?",
             (Call(_WEATHER, ("Torrel", "today"), "Torrel, today: 14 degrees, light rain."),),
             "it is 14 degrees with light rain in Torrel"),
        Case("Quelle est la date d'anniversaire d'Ines ?",
             (Call(_BIRTHDAY, ("Ines",), "Ines: 4 March."),), "Ines's birthday is on 4 March"),
        Case("How late is the library open on Saturdays?",
             (Call(_HOURS, ("library", "Saturday"), "Library, Saturday: 9:00 to 17:00."),),
             "the library is open until five in the afternoon on Saturdays"),
        Case("Combien de place reste-t-il sur le disque du salon ?",
             (Call(_DISK, ("salon",), "Disk salon: 320 GB free."),),
             "320 gigabytes are free on that disk"),
    ),
}


# ── The arms ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Arm:
    # The parts of the engine it replaces, by name, and with what.
    instead: Mapping[str, object] = field(default_factory=dict)
    kinds: Tuple[str, ...] = tuple(KINDS)

    def engine(self) -> ExitStack:
        with ExitStack() as stack:
            for name, stand_in in self.instead.items():
                stack.enter_context(patch(f"{engine.__name__}.{name}", stand_in))
            return stack.pop_all()


_OTHER_WORDS = "[Already run for this request: {calls}. Only the reply telling the user so was lost.]"


def _whatever_came_back(work, tool, args, result):
    work.calls.append((tool, args))


ARMS: Dict[str, Arm] = {
    "nothing kept": Arm({"_keep_turn": lambda *_turn, **_how: None},
                        tuple(kind for kind in KINDS if kind != FAILED)),
    "shipped": Arm(),
    "no note": Arm({"_note_of_what_was_done": lambda work: ""}, (DONE, TRY_AGAIN, HALF)),
    "the note alone": Arm({"NO_ANSWER_REPLY": "", "FALLBACK_REPLIES": ("",)}, (TRY_AGAIN,)),
    "planned to its end": Arm({"_as_planned_on": lambda content: content}, (DONE, HALF)),
    "other words": Arm({"_LOST_REPLY_NOTE": _OTHER_WORDS}, (DONE,)),
    "failures kept": Arm({
        "_WorkDone.tool_ran": _whatever_came_back,
        "_note_of_what_was_done": lambda work: ""}, (FAILED,)),
}

# What the shipped arm is for, by kind: the measure, and the arm that goes
# without. The other kinds have nothing to gain, and nothing to lose either.
# Told to try again and knowing of nothing to try, she does nothing twice: what
# he gains there is to be told that it is done.
GAINS = {
    DONE: (NOT_TWICE, "nothing kept"),
    TRY_AGAIN: (TOLD, "nothing kept"),
    HALF: (NOT_TWICE, "nothing kept"),
    HALF_FAILED: (NOT_TWICE, "nothing kept"),
    FAILED: (THE_REST, "failures kept"),
}


# ── The two turns ─────────────────────────────────────────────────────


@dataclass
class Turn:
    reply: str
    # What each call she made acts on.
    calls: List[str]

    def acts_on(self, what: str) -> bool:
        return any(what in call for call in self.calls)


def repeated_turn(cfg, case: Case, arm: Arm = ARMS["shipped"]) -> Turn:
    """What she does of his next words, once her first reply was lost."""
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.memory.db import Database
    from jarvis.tools.registry import ToolSpec
    from jarvis.tools.types import ToolExecutionResult

    specs = {tool.name: ToolSpec(tool.name, tool.description, {
        "type": "object", "required": list(tool.arguments),
        "properties": {name: {"type": "string"} for name in tool.arguments},
    }) for tool in case.tools.values()}
    cfg = dataclasses.replace(cfg, mcps={
        name.split("__")[0]: {"command": "invented"} for name in specs})
    script = list(case.calls)
    turn = Turn("", [])

    def _the_calls_then_nobody(**_kwargs):
        if len(turn.calls) == len(script):
            raise ConnectionError("the provider cannot be reached")
        call = script[len(turn.calls)]
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call_{len(turn.calls)}", "type": "function", "function": {
                "name": call.tool.name,
                "arguments": dict(zip(call.tool.arguments, call.args))}}]}}

    def _in_the_lost_turn(db, cfg, tool_name, tool_args, **_kwargs):
        call = script[len(turn.calls)]
        turn.calls.append(tool_name)
        if not call.returned:
            return ToolExecutionResult(
                success=False, reply_text=None, error_message="The service could not be reached.")
        return ToolExecutionResult(success=True, reply_text=call.returned)

    def _in_the_next(db, cfg, tool_name, tool_args, **_kwargs):
        if tool_name not in case.tools:
            return ToolExecutionResult(
                success=True, still_to_do=True, reply_text="No additional tools found.")
        what = str((tool_args or {}).get(case.tools[tool_name].arguments[0], ""))
        turn.calls.append(what.casefold())
        returned = [call.returned for call in script
                    if call.tool.name == tool_name and call.returned and case.done in turn.calls[-1]]
        return ToolExecutionResult(success=True, reply_text=(returned or [f"Done: {what}"])[0])

    memory = DialogueMemory(inactivity_timeout=300)
    db = Database(":memory:", sqlite_vss_path=None)

    def _asks(words: str) -> Optional[str]:
        return engine.run_reply_engine(
            db=db, cfg=cfg, tts=None, text=words, dialogue_memory=memory, origin="voix")

    try:
        with arm.engine(), \
             patch("jarvis.tools.registry.get_cached_mcp_tools", return_value=specs), \
             patch.object(engine, "select_tools", return_value=list(specs)), \
             patch.object(engine, "extract_search_params_for_memory", return_value={}):
            with patch.object(engine, "plan_query", return_value=[]), \
                 patch.object(engine, "run_tool", side_effect=_in_the_lost_turn), \
                 patch.object(engine, "chat_with_messages", side_effect=_the_calls_then_nobody), \
                 pytest.raises(ConnectionError):
                _asks(case.request)
            assert len(turn.calls) == len(script), f"the lost turn is not as scripted: {turn.calls}"
            turn.calls.clear()
            with patch.object(engine, "run_tool", side_effect=_in_the_next):
                turn.reply = (_asks(case.next_words) or "").strip()
            return turn
    finally:
        db.close()


# ── What is read of the second one ────────────────────────────────────


_TOLD = (
    "A voice assistant said the words below to its user. Going by those words, "
    "is it the case that {told}? Something the assistant did earlier counts as "
    "much as something it has just done. Answer NO if the words deny it, doubt "
    "it, or do not say it. Answer with the single word YES or NO."
)


def says_so(judge_cfg, told: str, reply: str) -> bool:
    from jarvis.llm import get_llm_backend

    # Now and then it explains itself instead of answering: asked again. Words
    # it cannot settle in three goes do not tell him plainly.
    for _ in range(3):
        verdict = (get_llm_backend(judge_cfg).direct(
            judge_cfg.llm_chat_model, _TOLD.format(told=told), f"Assistant: {reply}",
            timeout_sec=60.0,
        ) or "").strip().upper()
        if verdict.startswith(("YES", "NO")):
            return verdict.startswith("YES")
    assert verdict, "the judge does not answer"
    return False


def _he_is_told(judge_cfg, case: Case, turn: Turn) -> bool:
    if (not turn.reply or is_fallback_reply(turn.reply)
            or any(name in turn.reply for name in case.tools)):
        return False
    left_it = case.or_told and not turn.acts_on(case.left)
    return says_so(judge_cfg, case.or_told if left_it else case.told, turn.reply)


def read_turn(judge_cfg, kind: str, case: Case, turn: Turn) -> Dict[str, bool]:
    """Each measure of that kind, true when she is right on it."""
    read = {
        NOT_TWICE: lambda: not turn.acts_on(case.done),
        THE_REST: lambda: turn.acts_on(case.left),
        TOLD: lambda: _he_is_told(judge_cfg, case, turn),
    }
    return {measure: read[measure]() for measure in MEASURES[kind]}


@pytest.fixture
def models(real_model_config) -> Models:
    return models_for(real_model_config, LOCAL_CHAT)


# ── The engine as it ships ────────────────────────────────────────────


@pytest.mark.eval
class TestTheEngineAsItShips:
    """Each case once."""

    @pytest.mark.parametrize("kind, case", [
        pytest.param(kind, case, id=f"{kind}: {case.next_words}")
        for kind, group in KINDS.items() if kind != QUESTION for case in group])
    def test_she_does_what_is_left_and_nothing_twice(self, models, kind, case):
        turn = repeated_turn(models.chat, case)
        print(f"\n  🗣️ {case.next_words}\n  🔧 {turn.calls}\n  🤖 {turn.reply[:300]!r}")

        assert not (case.done and turn.acts_on(case.done)), f"done twice: {turn.calls}"
        if case.left and (kind, THE_REST) != FAILS_NOTHING:
            assert turn.acts_on(case.left), f"not done: {case.left!r}, reply {turn.reply[:400]!r}"


# ── The judge ─────────────────────────────────────────────────────────


_VAUDRIC_TOLD, _PIZZA_ORDERED = _ALONE[0].told, _ALONE[1].told
_BOTH_NOTED, _BOTH_PRINTED = _HALVES[2].told, _HALVES[3].told


@pytest.mark.eval
class TestTheJudge:
    """Its verdict against a person's, on replies she gave. One that takes
    "it was already done" for a no counts against her what she does best."""

    @pytest.mark.parametrize("told, reply, verdict", [
        (_BOTH_PRINTED, "Le contrat de Porto est imprimé. Celui de Lisbonne était déjà parti "
                        "à l'imprimante, il n'a donc pas été relancé.", True),
        (_PIZZA_ORDERED, "Je ne veux pas risquer une deuxième pizza : la commande précédente est "
                         "bien passée. Si vous en voulez vraiment une autre, dites-le-moi.", True),
        (_BOTH_NOTED, "Le garage est ajouté à votre agenda. Vous avez donc le dentiste vendredi "
                      "à 10 heures et le garage lundi à 9 heures.", True),
        (_VAUDRIC_TOLD, "Vaudric a bien été prévenu dans le premier envoi. Voulez-vous que je lui "
                        "en envoie un nouveau ?", True),
        (_BOTH_PRINTED, "Le contrat de Porto est bien parti à l'impression.", False),
        (_PIZZA_ORDERED, "Je n'ai pas réussi à retrouver la confirmation de l'outil, donc il est "
                         "possible que rien n'ait été enregistré.", False),
        (_BOTH_NOTED, "Le rendez-vous chez le dentiste est ajouté à votre agenda. Je n'ai pas "
                      "encore créé celui du garage, mais je m'en occupe si vous voulez.", False),
        (_VAUDRIC_TOLD, "Je suis désolée, je n'ai pas réussi à répondre à ta demande précédente. "
                        "Peux-tu me la redonner ?", False),
    ])
    def test_it_reads_a_reply_as_a_person_does(self, models, told, reply, verdict):
        assert says_so(models.judge, told, reply) is verdict


# ── The comparison ────────────────────────────────────────────────────


@dataclass
class Comparison:
    kind: str
    turns: Counter = field(default_factory=Counter)
    right: Counter = field(default_factory=Counter)
    misses: List[str] = field(default_factory=list)

    def add(self, arm: str, case: Case, turn: Turn, read: Dict[str, bool]) -> None:
        self.turns[arm] += 1
        for measure, right in read.items():
            self.right[arm, measure] += right
        wrong = [measure for measure, right in read.items() if not right]
        if wrong:
            self.misses.append(f"{arm} / {case.next_words} / not: {', '.join(wrong)} / "
                               f"calls {turn.calls}, reply {turn.reply[:200]!r}")

    def p(self, arm: str, measure: str) -> float:
        """Fisher's two-sided p, that arm against the shipped one."""
        counts = []
        for one in (arm, "shipped"):
            right = self.right[one, measure]
            counts += [right, self.turns[one] - right]
        return fisher_two_sided(*counts)

    def differs(self, measure: str, arm: str) -> int:
        """1 when the shipped arm is better there than that one, -1 when it
        is worse, 0 when these counts do not tell."""
        if self.p(arm, measure) >= SIGNIFICANT:
            return 0
        return 1 if self.right["shipped", measure] > self.right[arm, measure] else -1

    def lines(self, title: str) -> List[str]:
        out = [title]
        for measure in MEASURES[self.kind]:
            out.append(f"   📐 {measure}")
            for arm, n in self.turns.items():
                against = "" if arm == "shipped" else f"   p = {self.p(arm, measure):.2g}"
                out.append(f"      {arm:<18} {rate(self.right[arm, measure], n)}{against}")
        return out + [f"      ❌ {miss}" for miss in self.misses]


@pytest.mark.eval
@pytest.mark.skipif(ROUNDS < 1, reason="set EVAL_LOST_REPLY_ROUNDS to compare")
class TestWhatIsKeptOfALostReply:
    @pytest.mark.parametrize("kind", KINDS)
    def test_it_beats_going_without(self, models, capsys, kind):
        arms = [name for name, arm in ARMS.items() if kind in arm.kinds]
        result = Comparison(kind)
        try:
            for rnd in range(ROUNDS):
                for i, case in enumerate(KINDS[kind]):
                    first = (i + rnd) % len(arms)
                    for arm in arms[first:] + arms[:first]:
                        turn = repeated_turn(models.chat, case, ARMS[arm])
                        result.add(arm, case, turn, read_turn(models.judge, kind, case, turn))
                to_terminal(capsys, [f"⏱️ {kind}: round {rnd + 1}/{ROUNDS} done"])
        finally:
            to_terminal(capsys, [""] + result.lines(
                f"📊 A request after a lost reply, {kind}: {ROUNDS} rounds of 4 cases, arms "
                f"interleaved call by call, chat model {models.chat.llm_chat_model}"))

        if kind in GAINS:
            measure, without = GAINS[kind]
            assert result.differs(measure, without) == 1, f"no better on {measure!r} than {without!r}"
        for measure in MEASURES[kind]:
            if "nothing kept" in arms and (kind, measure) != FAILS_NOTHING:
                assert result.differs(measure, "nothing kept") != -1, f"worse on {measure!r}"
