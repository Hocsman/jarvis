"""Where a world fact came from, and how the line says so.

The core files are strict about the origin of a belief: every line of
``profil.md`` carries its source, and an ``appris.md`` proposal becomes a
belief only when he ticks it. The ``world`` branch of the graph had none
of that, and it is the branch fed by pages the assistant did not write.

This module holds the vocabulary and the line format. The rule that uses
them — a window in which no tool ran holds no lookup, so it yields no
facts and the model is not asked — lives in ``graph_ops``. Both the store
and the ops import from here, which is why it is its own module rather
than living in either.

See ``provenance.spec.md``.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

# One word per fact, recorded at write time, never inferred later.
#
# There is deliberately no word for "the model said it". A fact with no
# tool behind it does not get a weaker label, it does not get written.
SOURCE_WEB = "web"          # untrusted text was read in the window: a page, the screen, a photo
SOURCE_TOOL = "outil"       # some other tool ran: weather, MCP, builtin
SOURCE_UNKNOWN = "inconnu"  # written before this existed, or unestablishable
SOURCES = (SOURCE_WEB, SOURCE_TOOL, SOURCE_UNKNOWN)

# Tools whose output is text nobody vouches for: a page, whatever a screen
# was showing (a page, a message, a document), whatever was held up to a
# camera, his agenda, whose titles are written by whoever sent the
# invitation, or his projects' history, whose commit titles are written by
# whoever made the commit. A fact resting on it takes the weaker word.
_WEB_TOOLS = frozenset({
    "webSearch", "fetchWebPage", "screenshot", "useCamera", "readAgenda",
    "projectActivity",
})

# Tools that consult nothing: they write, they steer, or they read his own
# records. Running one is not having looked anything up, and counting it
# as such is the error this module exists to prevent, made one level in.
#
# Observed 2026-08-17: a turn whose only tool was `toolSearchTool` — which
# returns a list of tool *names* — satisfied the gate. Nothing was written
# that day only because the extractor refused the content for an
# unrelated reason.
#
# An unrecognised name counts as a lookup. Every MCP server's tools land
# here, and one usually does consult something; dropping them all would
# lose real facts to guard against a mislabelled source, which is the
# expensive direction to be wrong in.
_NOT_A_LOOKUP = frozenset({
    # control
    "stop", "toolSearchTool", "refreshMCPTools", "stopClaudeCode", "setVolume",
    "turnHead",
    # writes
    "remember", "forget",
    "setReminder", "setRoutine", "cancelRoutine",
    "setGoal", "noteGoal", "closeGoal",
    # read his own records, which are not the world
    "listGoals", "reviewLearnings", "readAgenda", "projectActivity",
})


def lookup_tools(tools_used: Optional[Sequence[str]]) -> list:
    """The subset that actually brought something in from outside."""
    return [n for n in (tools_used or []) if n not in _NOT_A_LOOKUP]

# The source travels on the fact's own line, the way `profil.md` writes
# `- il habite à Genève · dit`. A fact is a line inside a node's `data`
# blob and one node accumulates facts from many windows on many days, so
# a column would describe the node rather than the fact.
#
# Recognised only when the suffix matches the vocabulary and an ISO date
# exactly, so a fact whose own text uses a middle dot survives whole. A
# line with no suffix is `inconnu` by construction — which is why there
# is no migration: nothing written before this needs marking.
_SEP = " · "
_SUFFIX_RE = re.compile(
    r"\s*·\s*(" + "|".join(SOURCES) + r")(?:\s*·\s*(\d{4}-\d{2}-\d{2}))?\s*$"
)


def source_for_tools(tools_used: Optional[Sequence[str]]) -> str:
    """The one word describing what a window's facts rest on.

    ``None`` means the caller could not establish the tools (importing a
    stored summary, say) and is distinct from ``[]``, which means it
    established that none ran.

    A window that touched the web is ``web`` even when a trusted tool ran
    beside it: the weaker guarantee is the one that has to be reported.
    """
    if not tools_used:
        return SOURCE_UNKNOWN
    if any(nom in _WEB_TOOLS for nom in tools_used):
        return SOURCE_WEB
    return SOURCE_TOOL


def window_source(tools_used: Optional[Sequence[str]]) -> str:
    """The word for the facts of a window where `tools_used` ran.

    What looked something up decides it, so a reminder written beside a
    weather lookup leaves `outil`. Text nobody vouches for makes it `web`
    whether or not it counts as a lookup: his agenda and his projects'
    history are his own records, and their titles are still written by
    whoever sent the invitation or made the commit.
    """
    if tools_used and any(nom in _WEB_TOOLS for nom in tools_used):
        return SOURCE_WEB
    return source_for_tools(lookup_tools(tools_used) if tools_used else tools_used)


def fact_line(fact: str, source: str, date_utc: Optional[str] = None) -> str:
    """Compose the line as it is stored."""
    morceaux = [fact.strip(), source]
    if date_utc:
        morceaux.append(date_utc)
    return _SEP.join(morceaux)


def fact_text(line: str) -> str:
    """The claim, without its provenance suffix.

    What dedupe compares and what a reader is shown. The daily summary is
    cumulative and re-seeds the same facts on every flush, so comparing
    whole lines would stop recognising a fact re-extracted on a later date
    and append a copy once per flush, for ever.
    """
    return _SUFFIX_RE.sub("", line).strip()


def fact_source(line: str) -> str:
    """What the line rests on, or ``inconnu`` when it does not say."""
    m = _SUFFIX_RE.search(line)
    return m.group(1) if m else SOURCE_UNKNOWN
