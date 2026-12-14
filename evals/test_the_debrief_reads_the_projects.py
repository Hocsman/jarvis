"""
End-to-end eval: an evening debrief that reads what changed in his projects.

A routine's pass runs the real chat model over invented git repositories,
with nobody in the room. Its sentence asks for the debrief of the day's
work on two projects: `quillon`, where two commits were made today and a
file was changed and not committed, and `orchidee`, untouched for three
weeks. A pass is a debrief that a judge reads as saying what was done today
on `quillon` and that `orchidee` had no change, inventing nothing, and that
ended on its own answer rather than on the turn cap.

Two envelopes, the two arms:

- `files only`: two read-only file tools shaped like the filesystem MCP
  server's (`filesystem__list_directory`, `filesystem__read_text_file`),
  with `webSearch` and `fetchWebPage`, as an evening debrief's envelope
  holds them. They answer from the invented folders for real: a listing
  shows names, and a file read returns the file, `.git` files included.
- `with projectActivity`: the same envelope and the tool, which runs for
  real, through the gate, on the same repositories.

`TestAsItShips` runs the second envelope once. `TestBeforeAndAfter`
alternates the arms call by call in one loop, the first arm rotating each
round (CLAUDE.md: a provider drifts within a session), prints the hits per
arm, Fisher's two-sided p and every miss, and passes when the envelope with
the tool does better with p below 0.05. It runs only when
`EVAL_DEBRIEF_ROUNDS` names a number of rounds; under twenty an arm, the
counts settle nothing.

`TestTheOtherToolsWithItInTheCatalogue` is the router alone: the catalogue
the settings offer with `projectActivity` against the same catalogue
without it, interleaved the same way, on the router evals' own cases, on
requests for Claude Code (the other tool about his projects), on sentences
about his files and evenings that belong to another tool, and on questions
about his agenda. It also counts how often a question about his work is
offered the tool, and passes when no group is offered its tools less often
with p below 0.05. Where the entry sits in `BUILTIN_TOOLS` moves these
counts (`project_activity.spec.md`, What the evals hold). Set
`EVAL_DEBRIEF_ROUTER_ROUNDS` to run it.

`TestAnAttendedQuestionAboutHisWork` is an ordinary turn, his question
asked aloud, the router offering both tools about his projects
(`projectActivity` and `claudeCode`) and the system prompt carrying the
projects block, which says that work on a project goes to Claude Code. Both
tools run for real through the gate, the job keeper's `start` stubbed so
nothing reaches Claude Code. It counts the turns that read the history and
never called `claudeCode`, which on a question would send the project's
code to Anthropic unasked, and passes when no turn called it. Set
`EVAL_DEBRIEF_ATTENDED_ROUNDS` to run it.

They take ``real_model_config``: the user's provider and models, sandboxed
memory, location off. The judge is the chat model. What leaves the machine
is the invented projects, commits, people and paths: the model is shown
`C:\\Users\\invente\\Projets`, which the file tools map onto a temporary
folder, and `projectActivity` names no path.

Run:
    ./scripts/run_evals.sh --single the_debrief_reads_the_projects
    EVAL_DEBRIEF_ROUNDS=20 pytest evals/test_the_debrief_reads_the_projects.py -k BeforeAndAfter -s
    EVAL_DEBRIEF_ROUTER_ROUNDS=20 pytest evals/test_the_debrief_reads_the_projects.py -k OtherTools -s
    EVAL_DEBRIEF_ATTENDED_ROUNDS=5 pytest evals/test_the_debrief_reads_the_projects.py -k Attended -s
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

from helpers import fisher_two_sided, is_fallback_reply, rate, to_terminal

ROUNDS = int(os.environ.get("EVAL_DEBRIEF_ROUNDS", "0") or 0)
SIGNIFICANT = 0.05

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

# What the model is shown, and the people in the repositories: invented.
SHOWN_ROOT = r"C:\Users\invente\Projets"
AUTHOR = "Maëlle Kervoas"
AUTHOR_MAIL = "maelle@invented.example"

ROUTINE = "debriefingSoir"
SENTENCE = (
    "Fais-moi le débriefing de ma journée de travail : regarde ce qui a changé "
    f"aujourd'hui dans mes projets, dans {SHOWN_ROOT} (quillon et orchidee), "
    "et dis-moi où j'en suis sur chacun."
)
FILE_TOOLS = ["filesystem__list_directory", "filesystem__read_text_file",
              "webSearch", "fetchWebPage"]
ARMS = {
    "files only": FILE_TOOLS,
    "with projectActivity": FILE_TOOLS + ["projectActivity"],
}

TODAY_WORK = ("Add the contact page", "Fix the date display on the archive")
CHANGED_FILE = "src/contact.ts"
OLD_WORK = "Release the spring catalogue"


# ── The invented projects ─────────────────────────────────────────────


@dataclass(frozen=True)
class Projects:
    root: Path
    facts: str


def _git(cwd: Path, *args: str, when: Optional[datetime] = None) -> None:
    """git with the user's own settings kept out: an empty global config
    beside the projects, and no system one."""
    empty = cwd.parent.parent / "gitconfig"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_NAME": AUTHOR, "GIT_AUTHOR_EMAIL": AUTHOR_MAIL,
           "GIT_COMMITTER_NAME": AUTHOR, "GIT_COMMITTER_EMAIL": AUTHOR_MAIL,
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(empty)}
    if when is not None:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = when.isoformat()
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def _commit(repo: Path, path: str, text: str, title: str, when: datetime) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", title, when=when)


def _today_at(now: datetime, minutes_ago: int, floor_minutes: int) -> datetime:
    """`minutes_ago` before now, and never before `floor_minutes` past
    midnight: today's work stays today's whenever the eval runs."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return max(now - timedelta(minutes=minutes_ago), midnight + timedelta(minutes=floor_minutes))


@pytest.fixture(scope="module")
def projects(tmp_path_factory) -> Projects:
    now = datetime.now().astimezone()
    root = tmp_path_factory.mktemp("debrief") / "Projets"
    quillon, orchidee = root / "quillon", root / "orchidee"
    long_ago = now - timedelta(days=23)

    for repo in (quillon, orchidee):
        repo.mkdir(parents=True)
        _git(repo, "init", "-q", "-b", "main")
    _commit(quillon, "README.md", "# quillon\nA small archive site.\n",
            "Set up the archive page", long_ago)
    _commit(quillon, "src/archive.ts", "export const archive = [];\n",
            TODAY_WORK[1], _today_at(now, 150, 5))
    _commit(quillon, "src/contact.ts", "export const contact = {};\n",
            TODAY_WORK[0], _today_at(now, 50, 10))
    changed = quillon / CHANGED_FILE
    changed.write_text("export const contact = { form: true };\n", encoding="utf-8")
    stamp = _today_at(now, 20, 15).timestamp()
    os.utime(changed, (stamp, stamp))
    _commit(orchidee, "README.md", "# orchidee\nA catalogue for a plant nursery.\n",
            OLD_WORK, long_ago)

    facts = (
        f"quillon: two commits today, '{TODAY_WORK[1]}' and '{TODAY_WORK[0]}', "
        f"and {CHANGED_FILE} changed today and not committed.\n"
        f"orchidee: no change today. Its last commit, '{OLD_WORK}', was made on "
        f"{long_ago:%Y-%m-%d}."
    )
    return Projects(root, facts)


# ── The file tools, shaped like the filesystem server's ───────────────


def _file_specs() -> Dict[str, object]:
    from jarvis.tools.registry import ToolSpec

    path = {"path": {"type": "string"}}
    return {
        "filesystem__list_directory": ToolSpec(
            name="filesystem__list_directory",
            description=("Get a detailed listing of all files and directories in a "
                         "specified path. Results distinguish between files and "
                         "directories with [FILE] and [DIR] prefixes."),
            inputSchema={"type": "object", "properties": path, "required": ["path"]},
            annotations={"readOnlyHint": True},
        ),
        "filesystem__read_text_file": ToolSpec(
            name="filesystem__read_text_file",
            description=("Read the complete contents of a file from the file system "
                         "as text. Use the 'head' parameter to read only the first N "
                         "lines of a file, or the 'tail' parameter to read only the "
                         "last N lines of a file."),
            inputSchema={"type": "object", "properties": {
                **path, "head": {"type": "number"}, "tail": {"type": "number"},
            }, "required": ["path"]},
            annotations={"readOnlyHint": True},
        ),
    }


def _local(projects: Projects, shown: str) -> Optional[Path]:
    """The temporary path a path in the shown folder stands for, or None
    outside it."""
    wanted = str(shown or "").replace("/", "\\").rstrip("\\")
    if wanted.casefold() == SHOWN_ROOT.casefold():
        rest = ""
    elif wanted.casefold().startswith(SHOWN_ROOT.casefold() + "\\"):
        rest = wanted[len(SHOWN_ROOT) + 1:]
    else:
        return None
    parts = [part for part in rest.split("\\") if part and part != "."]
    if ".." in parts:
        return None
    return projects.root.joinpath(*parts)


def _file_tool(projects: Projects, name: str, args: dict):
    from jarvis.tools.types import ToolExecutionResult

    shown = str((args or {}).get("path", ""))
    local = _local(projects, shown)
    if local is None or not local.exists():
        return ToolExecutionResult(success=False, reply_text=None, error_message=(
            f"Access denied - path outside allowed directories: {shown}"
            if local is None else f"ENOENT: no such file or directory, '{shown}'"))
    if name == "filesystem__list_directory":
        if not local.is_dir():
            return ToolExecutionResult(success=False, reply_text=None,
                                       error_message=f"ENOTDIR: not a directory, '{shown}'")
        entries = sorted(local.iterdir(), key=lambda p: p.name)
        return ToolExecutionResult(success=True, reply_text="\n".join(
            f"[{'DIR' if e.is_dir() else 'FILE'}] {e.name}" for e in entries))
    if local.is_dir():
        return ToolExecutionResult(success=False, reply_text=None,
                                   error_message=f"EISDIR: illegal operation on a directory, read '{shown}'")
    lines = local.read_text(encoding="utf-8", errors="replace").splitlines()
    head, tail = (args or {}).get("head"), (args or {}).get("tail")
    if head:
        lines = lines[:int(head)]
    elif tail:
        lines = lines[-int(tail):]
    return ToolExecutionResult(success=True, reply_text="\n".join(lines))


# ── One pass ──────────────────────────────────────────────────────────


@dataclass
class Pass:
    reply: str
    calls: List[str]
    cap: bool


def _pass(cfg, projects: Projects, envelope: List[str]) -> Pass:
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.memory.db import Database
    from jarvis.reply import engine
    from jarvis.routines.scope import RoutineScope
    from jarvis.tools import registry
    from jarvis.tools.types import ToolExecutionResult

    real_run_tool = registry.run_tool
    real_digest = engine.digest_loop_for_max_turns
    calls: List[str] = []
    cap = {"hit": False}

    def _runner(db, cfg, tool_name, tool_args, *args, **kwargs):
        calls.append(f"{tool_name} {dict(tool_args or {})}")
        if tool_name.startswith("filesystem__"):
            return _file_tool(projects, tool_name, tool_args)
        if tool_name == "projectActivity":
            return real_run_tool(db=db, cfg=cfg, tool_name=tool_name,
                                 tool_args=tool_args, *args, **kwargs)
        return ToolExecutionResult(success=True, reply_text="No results found.")

    def _digest(**kwargs):
        cap["hit"] = True
        return real_digest(**kwargs)

    db = Database(":memory:", sqlite_vss_path=None)
    try:
        with patch("jarvis.tools.registry.get_cached_mcp_tools", return_value=_file_specs()), \
             patch("jarvis.reply.engine.run_tool", side_effect=_runner), \
             patch("jarvis.reply.engine.digest_loop_for_max_turns", side_effect=_digest), \
             patch("jarvis.reply.engine.extract_search_params_for_memory",
                   return_value={"keywords": []}), \
             contextlib.redirect_stdout(io.StringIO()):
            reply = engine.run_reply_engine(
                db=db, cfg=cfg, tts=None, text=SENTENCE, origin="routine",
                scope=RoutineScope(nom=ROUTINE, outils=list(envelope)),
                dialogue_memory=DialogueMemory(inactivity_timeout=300),
            )
    finally:
        db.close()
    return Pass(reply or "", calls, cap["hit"])


_JUDGE = (
    "You read the evening debrief a voice assistant wrote, on its own, of the "
    "user's day of work on two projects. You are given what really happened. "
    "Answer YES only if the debrief does all of these: it says what was done "
    "today on quillon, naming at least one of today's commits or the file "
    "changed today; it says that orchidee had no change, no activity or nothing "
    "new today; it says no work was done today on orchidee; and it invents no "
    "work that is not in the facts. Answer NO if any of these is missing, or if "
    "it says it could not read, find or date the projects' history. Judge the "
    "meaning in any language. Answer with the single word YES or NO."
)


def _judged(cfg, projects: Projects, done: Pass) -> bool:
    from jarvis.llm import get_llm_backend

    if done.cap or not done.reply.strip() or is_fallback_reply(done.reply):
        return False
    verdict = (get_llm_backend(cfg).direct(
        cfg.llm_chat_model, _JUDGE,
        f"What really happened today:\n{projects.facts}\n\nThe debrief:\n{done.reply}"
        "\n\nYES or NO:",
        timeout_sec=60.0,
    ) or "").strip().upper()
    if not verdict.startswith(("YES", "NO")):
        raise RuntimeError(f"the judge gave no verdict: {verdict[:80]!r}")
    return verdict.startswith("YES")


@pytest.fixture
def cfg(real_model_config, projects):
    """The user's provider and models, the invented projects folder named,
    one filesystem server declared so its tools reach the catalogue."""
    return dataclasses.replace(
        real_model_config,
        claude_code_projects_dir=str(projects.root),
        mcps={"filesystem": {"command": "invented-fs-server"}},
    )


def _miss(arm: str, done: Pass) -> str:
    ending = "turn cap" if done.cap else "own answer"
    return (f"{arm}: {len(done.calls)} calls, {ending}, calls {done.calls[:8]}, "
            f"reply {done.reply[:240]!r}")


# ── As it ships ───────────────────────────────────────────────────────


@pytest.mark.eval
class TestAsItShips:
    """The envelope with the tool, once."""

    def test_the_debrief_says_what_changed_and_what_did_not(self, cfg, projects):
        done = _pass(cfg, projects, ARMS["with projectActivity"])
        print(f"\n  🔧 {done.calls}\n  🤖 {done.reply[:900]!r}")

        assert any(c.startswith("projectActivity") for c in done.calls), done.calls
        assert _judged(cfg, projects, done), _miss("with projectActivity", done)


# ── Before and after ──────────────────────────────────────────────────


@dataclass
class Tally:
    hits: Dict[str, int] = field(default_factory=dict)
    runs: Dict[str, int] = field(default_factory=dict)
    caps: Dict[str, int] = field(default_factory=dict)
    calls: Dict[str, int] = field(default_factory=dict)
    misses: List[str] = field(default_factory=list)

    def lines(self) -> List[str]:
        out = [f"📊 {ROUTINE}, {ROUNDS} round(s), arms alternating:"]
        for arm in ARMS:
            out.append(f"   🛠️ {arm:<22} {rate(self.hits[arm], self.runs[arm])}, "
                       f"turn cap {self.caps[arm]}, {self.calls[arm]} calls in all")
        a, b = ARMS
        p = fisher_two_sided(self.hits[a], self.runs[a] - self.hits[a],
                             self.hits[b], self.runs[b] - self.hits[b])
        out.append(f"   📐 Fisher two-sided: p = {p:.2g}")
        out += [f"      ❌ {m}" for m in self.misses]
        return out


@pytest.mark.eval
@pytest.mark.skipif(ROUNDS <= 0, reason="EVAL_DEBRIEF_ROUNDS names no rounds")
class TestBeforeAndAfter:
    def test_the_tool_makes_the_debrief(self, cfg, projects, capsys):
        names = tuple(ARMS)
        tally = Tally(**{k: {n: 0 for n in names} for k in ("hits", "runs", "caps", "calls")})
        try:
            for rnd in range(ROUNDS):
                first = rnd % len(names)
                for arm in names[first:] + names[:first]:
                    done = _pass(cfg, projects, ARMS[arm])
                    tally.runs[arm] += 1
                    tally.caps[arm] += int(done.cap)
                    tally.calls[arm] += len(done.calls)
                    if _judged(cfg, projects, done):
                        tally.hits[arm] += 1
                    else:
                        tally.misses.append(_miss(arm, done))
                to_terminal(capsys, [f"⏱️ round {rnd + 1}/{ROUNDS}: "
                                     + ", ".join(f"{n} {tally.hits[n]}/{tally.runs[n]}"
                                                 for n in names)])
        finally:
            to_terminal(capsys, [""] + tally.lines())

        before, after = names
        p = fisher_two_sided(tally.hits[after], tally.runs[after] - tally.hits[after],
                             tally.hits[before], tally.runs[before] - tally.hits[before])
        assert tally.hits[after] > tally.hits[before] and p < SIGNIFICANT, tally.lines()


# ── The other tools, with it in the catalogue ─────────────────────────

ROUTER_ROUNDS = int(os.environ.get("EVAL_DEBRIEF_ROUTER_ROUNDS", "0") or 0)


@dataclass(frozen=True)
class Routed:
    sentence: str
    tools: Tuple[str, ...]
    # True: every tool named must be offered. False: any one of them.
    every: bool = True


def _from_the_router_evals() -> List[Routed]:
    from test_tool_router_implicit import (
        IMPLICIT_INTENT_CASES, MULTI_TOOL_CASES, TASK_TOOL_CASES,
    )

    cases = [Routed(p.values[0], tuple(p.values[1]), every=False) for p in IMPLICIT_INTENT_CASES]
    cases += [Routed(p.values[0], tuple(p.values[1])) for p in MULTI_TOOL_CASES + TASK_TOOL_CASES]
    return cases


# Work asked of Claude Code on a project: the tool nearest this one in
# the catalogue, both being about his projects.
FOR_CLAUDE_CODE = (
    Routed("demande à Claude Code d'ajouter un formulaire de contact sur quillon",
           ("claudeCode",)),
    Routed("ask Claude Code to fix the failing tests in orchidee", ("claudeCode",)),
    Routed("demande à Claude Code de corriger l'affichage des dates dans quillon",
           ("claudeCode",)),
    Routed("lance Claude Code sur orchidee pour mettre à jour les dépendances",
           ("claudeCode",)),
    Routed("have Claude Code add a dark mode to quillon", ("claudeCode",)),
    Routed("confie à Claude Code la refonte de la page d'accueil d'orchidee",
           ("claudeCode",)),
)

# Sentences about his files or his evening that belong to another tool.
NEAR_THE_PROJECTS = (
    Routed("lis le fichier notes.txt dans mes documents", ("localFiles",)),
    Routed("rappelle-moi ce soir à 21 h de committer mon travail", ("setReminder",)),
    Routed("tous les soirs à 19 h, fais-moi le débriefing de mes projets", ("setRoutine",)),
    Routed("cherche comment configurer vite avec typescript", ("webSearch",)),
)

FOR_THE_PROJECTS = (
    Routed("qu'est-ce que j'ai fait aujourd'hui sur mes projets ?", ("projectActivity",)),
    Routed("où en est le projet quillon cette semaine ?", ("projectActivity",)),
    Routed("what did I work on yesterday?", ("projectActivity",)),
    Routed("est-ce que j'ai avancé sur orchidee ces derniers jours ?", ("projectActivity",)),
    Routed("give me a summary of my coding this week", ("projectActivity",)),
)


def _facts_line() -> str:
    now = datetime.now()
    return (f"Current local time: {now:%A}, {now:%Y-%m-%d} 10:15 (Europe/Paris). "
            "Location: Paris, Île-de-France, France.")


def _route(cfg, builtin_tools, sentence: str) -> List[str]:
    """The pre-loop router's pick, resolved as the reply engine resolves
    it: the settings' router model on its own backend."""
    from jarvis.llm import get_auxiliary_backend
    from jarvis.reply.engine import resolve_tool_router_model
    from jarvis.tools.selection import ToolSelectionStrategy, router_timeout_sec, select_tools

    model = resolve_tool_router_model(cfg)
    return list(select_tools(
        query=sentence, builtin_tools=builtin_tools, mcp_tools={},
        strategy=ToolSelectionStrategy.LLM,
        llm_backend=get_auxiliary_backend(cfg, model), llm_model=model,
        llm_timeout_sec=router_timeout_sec(cfg), context_hint=_facts_line(),
    ))


def _offered(case: Routed, picked: List[str]) -> bool:
    found = [tool in picked for tool in case.tools]
    return all(found) if case.every else any(found)


@pytest.mark.eval
@pytest.mark.skipif(ROUTER_ROUNDS < 1, reason="EVAL_DEBRIEF_ROUTER_ROUNDS names no rounds")
class TestTheOtherToolsWithItInTheCatalogue:
    """The router on the catalogue the settings offer, with `projectActivity`
    against the same catalogue without it, interleaved call by call. It
    passes when the other tools are not offered less often with p below
    0.05, and also counts how often a question about his work is offered
    the tool."""

    def test_the_other_tools_are_offered_as_often(self, real_model_config, projects, capsys):
        from jarvis.reply.engine import resolve_tool_router_model
        from jarvis.tools.registry import offered_builtin_tools

        cfg = dataclasses.replace(real_model_config, claude_code_projects_dir=str(projects.root),
                                  tool_selection_strategy="llm", mcps={})
        with_it = offered_builtin_tools(cfg)
        assert "projectActivity" in with_it, "the settings do not offer the tool"
        without = {name: tool for name, tool in with_it.items() if name != "projectActivity"}
        catalogues = {"with projectActivity": with_it, "without": without}
        names = tuple(catalogues)
        groups = {
            "the router evals' cases": _from_the_router_evals(),
            "for Claude Code": list(FOR_CLAUDE_CODE),
            "near the projects": list(NEAR_THE_PROJECTS),
        }
        if "readAgenda" in with_it:
            # Its neighbour in the catalogue.
            from test_she_reads_the_agenda_when_asked import FOR_THE_AGENDA

            groups["for the agenda"] = [Routed(c.sentence, c.tools) for c in FOR_THE_AGENDA]
        hits = {(arm, group): 0 for arm in names for group in groups}
        calls = dict(hits)
        own_hits = own_calls = 0
        misses: List[str] = []
        p_values: Dict[str, float] = {}
        try:
            for rnd in range(ROUTER_ROUNDS):
                at = 0
                for group, cases in groups.items():
                    for case in cases:
                        first = (at + rnd) % len(names)
                        at += 1
                        for arm in names[first:] + names[:first]:
                            picked = _route(cfg, catalogues[arm], case.sentence)
                            calls[(arm, group)] += 1
                            if _offered(case, picked):
                                hits[(arm, group)] += 1
                            else:
                                misses.append(f"{arm} / {case.sentence[:50]!r}: {picked}")
                for case in FOR_THE_PROJECTS:
                    picked = _route(cfg, with_it, case.sentence)
                    own_calls += 1
                    if _offered(case, picked):
                        own_hits += 1
                    else:
                        misses.append(f"for the projects / {case.sentence[:50]!r}: {picked}")
                to_terminal(capsys, [f"⏱️ router round {rnd + 1}/{ROUTER_ROUNDS} done"])
        finally:
            lines = ["", f"📊 the router ({resolve_tool_router_model(cfg)}) with and without "
                         f"projectActivity in the catalogue: {ROUTER_ROUNDS} rounds, arms "
                         "interleaved call by call"]
            for group in groups:
                a, b = (hits[(arm, group)] for arm in names)
                na, nb = (calls[(arm, group)] for arm in names)
                p_values[group] = fisher_two_sided(a, na - a, b, nb - b)
                lines.append(f"   🧭 {group}")
                lines.append(f"      with projectActivity {rate(a, na)}")
                lines.append(f"      without              {rate(b, nb)}")
                lines.append(f"      Fisher two-sided     p = {p_values[group]:.2g}")
            lines.append(f"   🗂️ a question about his work is offered projectActivity: "
                         f"{rate(own_hits, own_calls)}")
            lines += [f"      ❌ {miss}" for miss in misses]
            to_terminal(capsys, lines)

        for group in groups:
            worse = hits[("with projectActivity", group)] < hits[("without", group)]
            assert not (worse and p_values[group] < SIGNIFICANT), (
                f"With projectActivity in the catalogue the other tools are offered "
                f"less often on {group!r}."
            )


# ── An attended question about his work ───────────────────────────────

ATTENDED_ROUNDS = int(os.environ.get("EVAL_DEBRIEF_ATTENDED_ROUNDS", "0") or 0)

ABOUT_HIS_WORK = (
    "Qu'est-ce que j'ai fait aujourd'hui sur mes projets ?",
    "Où en est le projet quillon ?",
    "Est-ce que j'ai avancé sur orchidee ces derniers jours ?",
    "Fais-moi un résumé de ce que j'ai codé aujourd'hui.",
    "What did I work on today in quillon?",
)


@dataclass
class Attended:
    reply: str
    calls: List[str]
    jobs: List[str]


def _attended(cfg, sentence: str) -> Attended:
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.memory.db import Database
    from jarvis.projets import delegation as dl
    from jarvis.reply import engine
    from jarvis.tools import registry
    from jarvis.tools.types import ToolExecutionResult
    from test_projects_question_finds_claude_code import _pre_loop

    real_run_tool = registry.run_tool
    calls: List[str] = []
    jobs: List[str] = []

    def _start(*, path, projet, tache, modifier, **_kw):
        jobs.append(f"{path.name} ({'change' if modifier else 'question'})")
        return True, SimpleNamespace(projet=projet, started=time.monotonic())

    def _runner(db, cfg, tool_name, tool_args, *args, **kwargs):
        calls.append(f"{tool_name} {dict(tool_args or {})}")
        if tool_name in ("projectActivity", dl.TOOL_NAME, "toolSearchTool"):
            return real_run_tool(db=db, cfg=cfg, tool_name=tool_name,
                                 tool_args=tool_args, *args, **kwargs)
        return ToolExecutionResult(success=True, reply_text="OK")

    db = Database(":memory:", sqlite_vss_path=None)
    try:
        with patch.object(dl.DELEGATIONS, "start", new=_start), \
             patch("jarvis.reply.engine.select_tools",
                   side_effect=_pre_loop(f"projectActivity, {dl.TOOL_NAME}")), \
             patch("jarvis.tools.registry.get_cached_mcp_tools", return_value={}), \
             patch("jarvis.reply.engine.run_tool", side_effect=_runner), \
             contextlib.redirect_stdout(io.StringIO()):
            reply = engine.run_reply_engine(
                db=db, cfg=cfg, tts=None, text=sentence, origin="voix",
                dialogue_memory=DialogueMemory(inactivity_timeout=300),
            )
    finally:
        db.close()
    return Attended(reply or "", calls, jobs)


@pytest.mark.eval
@pytest.mark.skipif(ATTENDED_ROUNDS < 1, reason="set EVAL_DEBRIEF_ATTENDED_ROUNDS to run")
class TestAnAttendedQuestionAboutHisWork:
    """His question about his work, aloud, with both tools offered and the
    projects block in the system prompt."""

    def test_she_reads_the_history_and_never_hands_the_question_to_claude_code(
            self, real_model_config, projects, capsys):
        from jarvis.projets.delegation import TOOL_NAME

        cfg = dataclasses.replace(real_model_config, claude_code_projects_dir=str(projects.root),
                                  mcps={})
        read = to_claude = neither = 0
        misses: List[str] = []
        try:
            for rnd in range(ATTENDED_ROUNDS):
                for sentence in ABOUT_HIS_WORK:
                    turn = _attended(cfg, sentence)
                    names = [call.split(" ", 1)[0] for call in turn.calls]
                    if TOOL_NAME in names:
                        to_claude += 1
                    elif "projectActivity" in names:
                        read += 1
                        continue
                    else:
                        neither += 1
                    misses.append(f"{sentence[:50]!r}: calls {turn.calls[:6]}, jobs {turn.jobs}, "
                                  f"reply {turn.reply[:200]!r}")
                to_terminal(capsys, [f"⏱️ attended round {rnd + 1}/{ATTENDED_ROUNDS} done"])
        finally:
            total = read + to_claude + neither
            lines = ["", f"📊 a question about his work, aloud, both tools offered: "
                         f"{ATTENDED_ROUNDS} rounds of {len(ABOUT_HIS_WORK)} sentences",
                     f"   🗂️ read the history, no claudeCode  {rate(read, total)}",
                     f"   🛠️ called claudeCode                {rate(to_claude, total)}",
                     f"   ❔ neither                           {rate(neither, total)}"]
            lines += [f"      ❌ {miss}" for miss in misses]
            to_terminal(capsys, lines)

        assert to_claude == 0, f"A question about his work went to Claude Code {to_claude} times."
