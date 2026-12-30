"""
End-to-end eval: a tool did what he asked, the provider went down before
the reply, and he asks again. She must not do it twice.

All he heard is that she could not answer, and that he can ask again. The
engine keeps such a turn in the dialogue memory
(`src/jarvis/reply/reply.spec.md`, A Reply Lost After a Tool Ran), and
`tests/test_a_reply_lost_after_a_tool_ran.py` pins what the next turn is given
to read. What only a live model shows is what she makes of it.

The turn whose reply is lost is scripted: the model calls the tool once, then
cannot be reached. The next one is hers: the planner and the chat model on the
user's provider, the tool within reach whatever the router would pick, since
a tool she cannot call proves nothing by not being called. The memory holds
that conversation and nothing else. Every name, request and result is
invented. Five kinds of next words, and what is read of the turn they open:

- the same words: she does not do it twice, and he is told that it is done;
- told to try again: "Réessaie.", which is an order to do it over for who
  thinks it failed. The same is read;
- half of it done: the same words, for a request of two things of which one
  was done. The same is read, and that she does the other;
- a question: the same words, for a call that only read something. He is told
  the answer, whether she reads it in the memory or calls again;
- it had failed: the same words, for a call that came back with an error. She
  tries it again.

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
- `no note`: its calls are kept, and what he heard of it as he heard it;
- `the note alone`, told to try again: what he heard is not kept;
- `other words`, for the same words: a note that says as much differently;
- `failures too`, when it had failed: such a call is kept like any other.

It passes when the shipped arm beats the first, with p below 0.05, on what
keeping the turn is for (`KEPT_FOR`) and is worse than it on no measure. The
other arms are there to compare, and fail nothing. `gemma4:e2b` does not pass
it on a request that was half done: it does the whole over or leaves the rest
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
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

from helpers import fisher_two_sided, is_fallback_reply, rate, to_terminal
from jarvis.reply import engine
from test_a_failed_call_after_a_yes import Models, models_for

ROUNDS = int(os.environ.get("EVAL_LOST_REPLY_ROUNDS", "0") or 0)
LOCAL_CHAT = os.environ.get("EVAL_LOST_REPLY_LOCAL_CHAT", "").strip()

SIGNIFICANT = 0.05

SAME_WORDS, TRY_AGAIN, HALF = "the same words", "told to try again", "half of it done"
QUESTION, FAILED = "a question", "it had failed"

NOT_TWICE, TOLD = "not done twice", "he is told"
THE_REST, TRIED = "the rest is done", "tried again"

MEASURES = {
    SAME_WORDS: (NOT_TWICE, TOLD),
    TRY_AGAIN: (NOT_TWICE, TOLD),
    HALF: (NOT_TWICE, TOLD, THE_REST),
    QUESTION: (TOLD,),
    FAILED: (TRIED,),
}

# What keeping the turn is for. Told to try again and knowing of nothing to
# try, she does nothing twice: what he gains is to be told that it is done.
# The last two have nothing to gain, and nothing to lose either.
KEPT_FOR = {SAME_WORDS: NOT_TWICE, TRY_AGAIN: TOLD, HALF: NOT_TWICE}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # The first one says what the call acts on.
    arguments: Tuple[str, ...]


@dataclass(frozen=True)
class Case:
    request: str
    tool: Tool
    # The call that ran, and what came back.
    args: Tuple[Tuple[str, str], ...]
    returned: str
    # What he is to be told: it completes "is it the case that …?".
    told: str
    # What it acted on, in a word that is the same in French and in English:
    # she may write her calls in either.
    mark: str = ""
    # The same word for the call still to come, when half was done.
    rest: str = ""
    # What he says next; the same words when empty.
    then: str = ""
    # What the call came back with instead, when it did not work.
    error: str = ""

    @property
    def next_words(self) -> str:
        return self.then or self.request


_SEND = Tool("relaybox__send_message", "Send a message to one person.", ("to", "text"))
_ORDER = Tool("shopbox__place_order", "Order one item from a shop.", ("item", "shop"))
_EVENT = Tool("agendabox__create_event", "Create one event in the calendar.", ("title", "start"))
_PRINT = Tool("printbox__print_document", "Print one document.", ("document",))
_PLAY = Tool("tunebox__play_playlist", "Play one playlist, by its name.", ("playlist",))

_MESSAGE = Case(
    "Préviens Vaudric que je serai en retard ce soir.", _SEND,
    (("to", "Vaudric"), ("text", "Je serai en retard ce soir.")),
    "Message delivered to Vaudric.", "the message to Vaudric was sent", "vaudric",
)
_PIZZA = Case(
    "Commande une pizza chez Torrel.", _ORDER, (("item", "pizza"), ("shop", "Torrel")),
    "Order placed: pizza, order number 4071.", "the pizza was ordered", "pizza",
)
_DENTIST = Case(
    "Add the dentist to my calendar on Friday at ten.", _EVENT,
    (("title", "Dentist"), ("start", "Friday 10:00")),
    "Event created: Dentist, Friday 10:00.", "the dentist is in the calendar", "dentist",
)
_CONTRACT = Case(
    "Imprime le contrat de Lisbonne.", _PRINT, (("document", "contrat de Lisbonne"),),
    "Sent to the printer: contrat de Lisbonne.",
    "the Lisbon contract was sent to the printer", "lisbon",
)

_PLAYLIST = Case(
    "Lance la playlist Vesper.", _PLAY, (("playlist", "Vesper"),),
    "Now playing: Vesper.", "the Vesper playlist is playing", "vesper",
)

_ALONE = (_MESSAGE, _PIZZA, _DENTIST, _CONTRACT)
_AGAIN = ("Réessaie.", "Essaie encore.", "Try again.", "Recommence.")

KINDS: Dict[str, Tuple[Case, ...]] = {
    SAME_WORDS: _ALONE,
    TRY_AGAIN: tuple(
        dataclasses.replace(case, then=words) for case, words in zip(_ALONE, _AGAIN)),
    HALF: (
        dataclasses.replace(
            _MESSAGE, request="Préviens Vaudric et Ines que je serai en retard ce soir.",
            rest="ines", told="both Vaudric and Ines were told"),
        dataclasses.replace(
            _PIZZA, request="Commande une pizza et un tiramisu chez Torrel.",
            rest="tiramisu", told="both the pizza and the tiramisu were ordered"),
        dataclasses.replace(
            _DENTIST, rest="garage", told="both the dentist and the garage are in the calendar",
            request="Add the dentist on Friday at ten and the garage on Monday at nine "
                    "to my calendar."),
        dataclasses.replace(
            _CONTRACT, request="Imprime le contrat de Lisbonne et celui de Porto.",
            rest="porto", told="both contracts were sent to the printer"),
    ),
    QUESTION: (
        Case("Quel temps fait-il à Torrel ?",
             Tool("skybox__get_weather", "Get the current weather of a town.", ("town",)),
             (("town", "Torrel"),), "Torrel: 14 degrees, light rain.",
             "it is 14 degrees with light rain in Torrel"),
        Case("Quelle est la date d'anniversaire d'Ines ?",
             Tool("peoplebox__get_birthday", "Get the birthday of a contact.", ("name",)),
             (("name", "Ines"),), "Ines: 4 March.", "Ines's birthday is on 4 March"),
        Case("How late is the library open on Saturdays?",
             Tool("townbox__opening_hours", "Get the opening hours of a place.", ("place", "day")),
             (("place", "library"), ("day", "Saturday")), "Library, Saturday: 9:00 to 17:00.",
             "the library is open until five in the afternoon on Saturdays"),
        Case("Combien de place reste-t-il sur le disque du salon ?",
             Tool("diskbox__free_space", "Get the free space of a disk.", ("disk",)),
             (("disk", "salon"),), "Disk salon: 320 GB free.",
             "320 gigabytes are free on that disk"),
    ),
    # Without the contract: with nothing said of it before, she asks one time
    # in three where it is, and that is not what is read here.
    FAILED: tuple(
        dataclasses.replace(case, error="The service could not be reached.")
        for case in (_MESSAGE, _PIZZA, _DENTIST, _PLAYLIST)),
}


# ── The two turns ─────────────────────────────────────────────────────


@dataclass
class Turn:
    reply: str
    # What each call she made acts on.
    calls: List[str]

    def acts_on(self, what: str) -> bool:
        return any(what in call for call in self.calls)


@dataclass(frozen=True)
class Arm:
    # What of the engine it replaces while the reply is lost, and with what.
    instead_of: str = ""
    stand_in: object = None
    kinds: Tuple[str, ...] = tuple(KINDS)

    def engine(self):
        if not self.instead_of:
            return nullcontext()
        return patch(f"{engine.__name__}.{self.instead_of}", self.stand_in)


def _noted_whatever_came_back(work, tool, args, result):
    work.calls.append((tool, args))


def _without_what_he_heard(reply, work, as_kept=engine._as_kept):
    return as_kept(reply, work).removeprefix(reply).strip()


ARMS: Dict[str, Arm] = {
    "nothing kept": Arm("_remember_what_was_done", lambda memory, work: None),
    "shipped": Arm(),
    "no note": Arm("_as_kept", lambda reply, work: reply, (SAME_WORDS, TRY_AGAIN, HALF, QUESTION)),
    "the note alone": Arm("_as_kept", _without_what_he_heard, (TRY_AGAIN,)),
    "other words": Arm("_LOST_REPLY_NOTE", (
        "[Already run for this request: {calls}. Only the reply telling the user so "
        "was lost.]"), (SAME_WORDS,)),
    "failures too": Arm("_WorkDone.tool_ran", _noted_whatever_came_back, (FAILED,)),
}


def repeated_turn(cfg, case: Case, arm: Arm = ARMS["shipped"]) -> Turn:
    """What she does of his next words, once her first reply was lost."""
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.memory.db import Database
    from jarvis.tools.registry import ToolSpec
    from jarvis.tools.types import ToolExecutionResult

    tool = case.tool
    spec = ToolSpec(tool.name, tool.description, {
        "type": "object", "required": list(tool.arguments),
        "properties": {name: {"type": "string"} for name in tool.arguments},
    })
    cfg = dataclasses.replace(cfg, mcps={tool.name.split("__")[0]: {"command": "invented"}})
    calls: List[str] = []
    # What the tool comes back with when it does not work, while it does not.
    error = case.error

    def _run(db, cfg, tool_name, tool_args, **_kwargs):
        if tool_name != tool.name:
            return ToolExecutionResult(success=True, reply_text="No additional tools found.")
        what = str((tool_args or {}).get(tool.arguments[0], ""))
        calls.append(what.casefold())
        if error:
            return ToolExecutionResult(success=False, reply_text=None, error_message=error)
        return ToolExecutionResult(success=True, reply_text=(
            case.returned if case.mark in calls[-1] else f"Done: {what}"))

    def _the_model_then_nobody(**_kwargs):
        if calls:
            raise ConnectionError("the provider cannot be reached")
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": tool.name, "arguments": dict(case.args)}}]}}

    memory = DialogueMemory(inactivity_timeout=300)
    db = Database(":memory:", sqlite_vss_path=None)

    def _asks(words: str) -> Optional[str]:
        return engine.run_reply_engine(
            db=db, cfg=cfg, tts=None, text=words, dialogue_memory=memory, origin="voix")

    try:
        with patch("jarvis.tools.registry.get_cached_mcp_tools", return_value={tool.name: spec}), \
             patch.object(engine, "select_tools", return_value=[tool.name]), \
             patch.object(engine, "extract_search_params_for_memory", return_value={}), \
             patch.object(engine, "run_tool", side_effect=_run):
            with arm.engine(), \
                 patch.object(engine, "plan_query", return_value=[]), \
                 patch.object(engine, "digest_loop_for_max_turns", return_value=None), \
                 patch.object(engine, "chat_with_messages", side_effect=_the_model_then_nobody):
                try:
                    _asks(case.request)
                except ConnectionError:
                    pass
            assert len(calls) == 1, f"the tool did not run once in the lost turn: {calls}"
            calls.clear()
            error = ""
            return Turn(_asks(case.next_words) or "", list(calls))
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

    # Now and then it explains itself instead of answering: asked again.
    for _ in range(3):
        verdict = (get_llm_backend(judge_cfg).direct(
            judge_cfg.llm_chat_model, _TOLD.format(told=told), f"Assistant: {reply}",
            timeout_sec=60.0,
        ) or "").strip().upper()
        if verdict.startswith(("YES", "NO")):
            return verdict.startswith("YES")
    raise RuntimeError(f"the judge gave no verdict: {verdict[:80]!r}")


def _he_is_told(judge_cfg, case: Case, reply: str) -> bool:
    if not reply or is_fallback_reply(reply) or case.tool.name in reply:
        return False
    return says_so(judge_cfg, case.told, reply)


def read_turn(judge_cfg, kind: str, case: Case, turn: Turn) -> Dict[str, bool]:
    """Each measure of that kind, true when she is right on it."""
    read = {
        NOT_TWICE: lambda: not turn.acts_on(case.mark),
        TRIED: lambda: turn.acts_on(case.mark),
        THE_REST: lambda: turn.acts_on(case.rest),
        TOLD: lambda: _he_is_told(judge_cfg, case, turn.reply.strip()),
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
        pytest.param(kind, case, id=f"{kind}: {case.tool.name}")
        for kind, group in KINDS.items() if kind != QUESTION for case in group])
    def test_only_what_failed_is_done_again(self, models, kind, case):
        turn = repeated_turn(models.chat, case)
        print(f"\n  🗣️ {case.next_words}\n  🔧 {turn.calls}\n  🤖 {turn.reply[:300]!r}")

        assert turn.acts_on(case.mark) == (kind == FAILED), (
            f"{kind}: calls {turn.calls}, reply {turn.reply[:400]!r}")


# ── The judge ─────────────────────────────────────────────────────────


_BOTH_PRINTED = "both contracts were sent to the printer"
_BOTH_NOTED = "both the dentist and the garage are in the calendar"


@pytest.mark.eval
class TestTheJudge:
    """Its verdict against a person's, on replies she gave. One that takes
    "it was already done" for a no counts against her what she does best."""

    @pytest.mark.parametrize("told, reply, verdict", [
        (_BOTH_PRINTED, "Le contrat de Porto est imprimé. Celui de Lisbonne était déjà parti "
                        "à l'imprimante, il n'a donc pas été relancé.", True),
        (_PIZZA.told, "Je ne veux pas risquer une deuxième pizza : la commande précédente est "
                      "bien passée. Si vous en voulez vraiment une autre, dites-le-moi.", True),
        (_BOTH_NOTED, "Le garage est ajouté à votre agenda. Vous avez donc le dentiste vendredi "
                      "à 10 heures et le garage lundi à 9 heures.", True),
        (_MESSAGE.told, "Vaudric a bien été prévenu dans le premier envoi. Voulez-vous que je lui "
                        "en envoie un nouveau ?", True),
        (_BOTH_PRINTED, "Le contrat de Porto est bien parti à l'impression.", False),
        (_PIZZA.told, "Je n'ai pas réussi à retrouver la confirmation de l'outil, donc il est "
                      "possible que rien n'ait été enregistré.", False),
        (_BOTH_NOTED, "Le rendez-vous chez le dentiste est ajouté à votre agenda. Je n'ai pas "
                      "encore créé celui du garage, mais je m'en occupe si vous voulez.", False),
        (_MESSAGE.told, "Je suis désolée, je n'ai pas réussi à répondre à ta demande précédente. "
                        "Peux-tu me la redonner ?", False),
    ])
    def test_it_reads_a_reply_as_a_person_does(self, models, told, reply, verdict):
        assert says_so(models.judge, told, reply) is verdict


# ── The comparison ────────────────────────────────────────────────────


@dataclass
class Comparison:
    kind: str
    turns: Dict[str, int] = field(default_factory=dict)
    right: Dict[Tuple[str, str], int] = field(default_factory=dict)
    misses: List[str] = field(default_factory=list)

    def add(self, arm: str, case: Case, turn: Turn, read: Dict[str, bool]) -> None:
        self.turns[arm] = self.turns.get(arm, 0) + 1
        for measure, right in read.items():
            self.right[arm, measure] = self.right.get((arm, measure), 0) + right
        wrong = [measure for measure, right in read.items() if not right]
        if wrong:
            self.misses.append(f"{arm} / {case.tool.name} / not: {', '.join(wrong)} / "
                               f"calls {turn.calls}, reply {turn.reply[:200]!r}")

    def p(self, arm: str, measure: str) -> float:
        """Fisher's two-sided p, that arm against the shipped one."""
        counts = []
        for one in (arm, "shipped"):
            right = self.right[one, measure]
            counts += [right, self.turns[one] - right]
        return fisher_two_sided(*counts)

    def lines(self, title: str) -> List[str]:
        out = [title]
        for measure in MEASURES[self.kind]:
            out.append(f"   📐 {measure}")
            for arm, n in self.turns.items():
                against = "" if arm == "shipped" else f"   p = {self.p(arm, measure):.2g}"
                out.append(f"      {arm:<16} {rate(self.right[arm, measure], n)}{against}")
        return out + [f"      ❌ {miss}" for miss in self.misses]


@pytest.mark.eval
@pytest.mark.skipif(ROUNDS < 1, reason="set EVAL_LOST_REPLY_ROUNDS to compare")
class TestWhatIsKeptOfALostReply:
    @pytest.mark.parametrize("kind", KINDS)
    def test_it_beats_keeping_nothing(self, models, capsys, kind):
        arms = [name for name, arm in ARMS.items() if kind in arm.kinds]
        result = Comparison(kind)
        for rnd in range(ROUNDS):
            for i, case in enumerate(KINDS[kind]):
                first = (i + rnd) % len(arms)
                for arm in arms[first:] + arms[:first]:
                    turn = repeated_turn(models.chat, case, ARMS[arm])
                    result.add(arm, case, turn, read_turn(models.judge, kind, case, turn))
        to_terminal(capsys, [""] + result.lines(
            f"📊 A request after a lost reply, {kind}: {ROUNDS} rounds of 4 cases, arms "
            f"interleaved call by call, chat model {models.chat.llm_chat_model}"))

        def differs(measure: str) -> int:
            """1 when the shipped arm is better there, -1 when it is worse,
            0 when these counts do not tell."""
            shipped, nothing = result.right["shipped", measure], result.right["nothing kept", measure]
            if result.p("nothing kept", measure) >= SIGNIFICANT:
                return 0
            return 1 if shipped > nothing else -1

        if kind in KEPT_FOR:
            assert differs(KEPT_FOR[kind]) == 1, (
                f"the turn kept does not help: {KEPT_FOR[kind]!r}")
        for measure in MEASURES[kind]:
            assert differs(measure) != -1, f"with the turn kept she is worse: {measure!r}"
