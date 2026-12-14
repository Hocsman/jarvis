"""Project activity: what changed in the user's projects, read from git.

Read-only by construction: two git commands per project, with fixed
arguments, that leave the repository as they found it. Only the time and
title of each commit of the period and the names of the files not
committed come back, fenced as untrusted data, since a repository carries
other people's commits too. See `project_activity.spec.md`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...debug import debug_log
from ...projets import delegation as dl
from ...utils import fence
from ...utils.invisible import without_invisible
from ...utils.time_context import machine_zone, spell_day
from ..base import Tool, ToolContext
from ..types import ToolExecutionResult

# A month at most: past that a debrief is a history.
MAX_JOURS = 30
# Written out per project; the rest are counted on a line of their own.
MAX_COMMITS = 15
MAX_FILES = 10
# Every project of a busy week fits; past this a small model has no
# context left for the question.
MAX_CHARS = 6_000
# A commit title or a file name, each on its one line.
MAX_TITLE_CHARS = 120
# How much of a title is looked at before anything is taken out of it.
_TITLE_READ_CHARS = 1_000
# One git command, and the whole reading: no project is started past it.
_GIT_TIMEOUT_SEC = 10.0
_READ_WALL_SEC = 30.0

# Whitespace of every kind and the control characters: what could break a
# line or hide in one.
_BREAKS_RE = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")
_WHOLE_NUMBER_RE = re.compile(r"^[+-]?\d+$")
_FIELD_SEP = "\x1f"

# Why a project was not read, in the words of the result.
_TOO_LONG = "the reading took too long"
_GIT_FAILED = "git could not read it"
_HOLDS_STORE = "it holds Yuba's own files"

_NOT_SET = (
    "The projects folder is not set: the setting claude_code_projects_dir "
    "names no folder, so the projects' history cannot be read."
)
_NO_FOLDER = "The projects folder named in the settings does not exist."
_NO_GIT = "git was not found on this computer, so the projects' history cannot be read."
_NO_PROJECT = "The projects folder holds no project."


def _zone() -> Tuple[tzinfo, str]:
    """The zone the period is resolved and the times shown in, and its
    name when it has one."""
    return machine_zone()


def _now(zone: tzinfo) -> datetime:
    return datetime.now(zone)


def _monotonic() -> float:
    return time.monotonic()


def _git_executable() -> Optional[str]:
    """git's full path, looked up on PATH by the daemon."""
    return shutil.which("git")


def _jours(value: Any) -> int:
    """`jours` as a whole number in its range: one outside it is brought
    to its nearest end, and anything that is not a whole number is 1."""
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    elif isinstance(value, str) and _WHOLE_NUMBER_RE.match(value.strip()):
        number = int(value.strip())
    else:
        return 1
    return min(max(number, 1), MAX_JOURS)


def _shown(text: str) -> str:
    """A title or a name as it is returned: on one line, without the
    characters that show nothing of themselves, and no longer than
    `MAX_TITLE_CHARS`."""
    text = without_invisible(text[:_TITLE_READ_CHARS])
    text = _BREAKS_RE.sub(" ", text).strip()
    if len(text) > MAX_TITLE_CHARS:
        text = text[:MAX_TITLE_CHARS].rstrip() + "…"
    return text


def _stamp(moment: datetime) -> str:
    return (f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d} "
            f"{moment.hour:02d}:{moment.minute:02d}")


def _day(moment: datetime) -> str:
    return f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


# ── Running git ───────────────────────────────────────────────────────


class _Unread(Exception):
    """A project git could not read, and why, in the result's words."""


def _git_env(root: Path) -> Dict[str, str]:
    env = {
        **os.environ,
        # `status` refreshes the index file when it can: a write.
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        # Never look above the projects folder for a repository.
        "GIT_CEILING_DIRECTORIES": str(root),
    }
    if os.name == "nt":
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    return env


def _run_git(git: str, project: Path, env: Dict[str, str], *args: str) -> str:
    argv = [
        git, "-C", str(project),
        # A repository's config can name a program `status` runs.
        "-c", "core.fsmonitor=false",
        "--no-pager", *args,
    ]
    kwargs: Dict[str, Any] = dict(
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, timeout=_GIT_TIMEOUT_SEC,
    )
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run(argv, **kwargs)
    except subprocess.TimeoutExpired:
        raise _Unread(_TOO_LONG) from None
    except OSError:
        raise _Unread(_GIT_FAILED) from None
    if done.returncode != 0:
        raise _Unread(_GIT_FAILED)
    return done.stdout.decode("utf-8", errors="replace")


# ── Reading one project ───────────────────────────────────────────────


@dataclass
class _Activity:
    """What one project's repository says about the period."""

    name: str
    commits: List[Tuple[datetime, str]] = field(default_factory=list)
    more_commits: int = 0
    last_commit: Optional[datetime] = None
    # Files not committed: those changed in the period with when, and
    # those with no time to read (deleted), newest first.
    files: List[Tuple[Optional[datetime], str, str]] = field(default_factory=list)
    older_files: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.commits) or any(when for when, _k, _p in self.files)

    @property
    def latest(self) -> datetime:
        moments = [when for when, _t in self.commits]
        moments += [when for when, _k, _p in self.files if when]
        return max(moments)

    @property
    def not_committed(self) -> int:
        return len(self.files) + self.older_files


def _kind(xy: str) -> str:
    """How a file changed, from the two letters `git status` gives."""
    if xy == "??":
        return "new"
    if "U" in xy or xy in ("AA", "DD"):
        return "in conflict"
    if "D" in xy:
        return "deleted"
    if "R" in xy:
        return "renamed"
    if "A" in xy or "C" in xy:
        return "new"
    return "modified"


def _commits(git, project, env, start, zone, activity: _Activity) -> None:
    out = _run_git(
        git, project, env,
        "log", "--branches", "--no-merges", "--date-order",
        f"-n{MAX_COMMITS + 1}", "-z", f"--format=%ct{_FIELD_SEP}%B",
    )
    entries = []
    for record in out.split("\0"):
        stamp, _sep, message = record.partition(_FIELD_SEP)
        if not _WHOLE_NUMBER_RE.match(stamp.strip()):
            continue
        when = datetime.fromtimestamp(int(stamp.strip()), zone)
        entries.append((when, _shown(message.strip().split("\n", 1)[0])))
    entries.sort(key=lambda entry: entry[0], reverse=True)
    if entries:
        activity.last_commit = entries[0][0]
    in_period = [entry for entry in entries if entry[0] >= start]
    activity.commits = in_period[:MAX_COMMITS]
    if len(in_period) > MAX_COMMITS:
        counted = _run_git(
            git, project, env,
            "rev-list", "--count", "--branches", "--no-merges",
            f"--max-age={int(start.timestamp())}",
        )
        total = int(counted.strip()) if counted.strip().isdigit() else len(in_period)
        activity.more_commits = max(total - MAX_COMMITS, len(in_period) - MAX_COMMITS)


def _files(git, project, env, start, zone, activity: _Activity) -> None:
    out = _run_git(
        git, project, env,
        "status", "--porcelain=v1", "-z", "--untracked-files=normal",
        "--ignore-submodules=all",
    )
    tokens = out.split("\0")
    found: List[Tuple[Optional[datetime], str, str]] = []
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        xy, path = entry[:2], entry[3:]
        if "R" in xy or "C" in xy:
            i += 1  # the path it came from
        kind = _kind(xy)
        when: Optional[datetime] = None
        if kind != "deleted":
            try:
                when = datetime.fromtimestamp(os.lstat(project / path).st_mtime, zone)
            except (OSError, ValueError):
                when = None
        if when is not None and when < start:
            activity.older_files += 1
            continue
        found.append((when, kind, _shown(path)))
    dated = sorted((f for f in found if f[0]), key=lambda f: f[0], reverse=True)
    activity.files = dated + [f for f in found if not f[0]]


def _read_project(git, project: Path, env, start, zone) -> _Activity:
    activity = _Activity(name=_shown(project.name))
    _commits(git, project, env, start, zone, activity)
    _files(git, project, env, start, zone, activity)
    return activity


# ── What comes back ───────────────────────────────────────────────────


def _section(activity: _Activity) -> List[str]:
    lines = [activity.name]
    for when, title in activity.commits:
        lines.append(f"- commit {_stamp(when)}: {title}")
    if activity.more_commits:
        lines.append(f"- {activity.more_commits} more "
                     f"commit{'' if activity.more_commits == 1 else 's'} in this period")
    for when, kind, path in activity.files[:MAX_FILES]:
        at = f" {_stamp(when)}" if when else ""
        lines.append(f"- not committed, {kind}{at}: {path}")
    beyond = len(activity.files) - MAX_FILES
    if beyond > 0:
        lines.append(f"- not committed: {beyond} more "
                     f"file{'' if beyond == 1 else 's'} changed in this period")
    if activity.older_files:
        lines.append(f"- not committed: {activity.older_files} more "
                     f"file{'' if activity.older_files == 1 else 's'}, "
                     "last changed before this period")
    return lines


def _quiet(activity: _Activity) -> str:
    last = (f"last commit {_day(activity.last_commit)}"
            if activity.last_commit else "no commit")
    if activity.not_committed:
        last += f", {_plural(activity.not_committed, 'file')} not committed"
    return f"{activity.name} ({last})"


def _listing(read: List[_Activity], not_repos: List[str],
             unread: List[Tuple[str, str]]) -> str:
    changed = sorted((a for a in read if a.changed), key=lambda a: a.latest, reverse=True)
    quiet = [a for a in read if not a.changed]
    lines: List[str] = []
    for activity in changed:
        lines += _section(activity)
    if quiet:
        lines.append("No change in this period: " + ", ".join(_quiet(a) for a in quiet))
    if not_repos:
        lines.append("Not a git repository, not read: " + ", ".join(not_repos))
    if unread:
        lines.append("Not read: " + ", ".join(f"{name} ({why})" for name, why in unread))
    return "\n".join(lines)


class ProjectActivityTool(Tool):
    """Reads what changed in the user's projects. It has no way to change
    them."""

    def risk_for(self, args):
        """`lecture`, though it takes something of his to the reply model:
        what was done in the folder he named for her to work on, never what
        a file holds. A routine reaches only `lecture`, and an evening
        debrief is what this exists for (`project_activity.spec.md`)."""
        from ..policy import RISK_READ

        return RISK_READ

    def offered(self, cfg) -> bool:
        """Only once the projects folder is named."""
        return bool(str(getattr(cfg, "claude_code_projects_dir", "") or "").strip())

    @property
    def name(self) -> str:
        return "projectActivity"

    @property
    def description(self) -> str:
        # The planner reads the first 120 characters, the router the first
        # sentence, the chat model all of it: what the tool is for comes
        # first, in the words he asks with.
        return (
            "Read what changed recently in the user's own code projects, from "
            "git: what they worked on today or in the last days, project by "
            "project. Use it when they ask what they did or worked on, for a "
            "debrief or a summary of their work, or how a project has moved "
            "lately. It only reads: it changes nothing and runs no code of the "
            "projects. Returns, for each project that changed, the time and "
            "title of each commit and the names of the files not yet committed, "
            "and names the projects where nothing changed. `projet` is one "
            "project as the user named it, or empty for every project; `jours` "
            "is how many days to look back, today counting as 1."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "projet": {
                    "type": "string",
                    "description": (
                        "OPTIONAL. One project, as the user named it. Empty: "
                        "every project."
                    ),
                },
                "jours": {
                    "type": "integer",
                    "description": (
                        "OPTIONAL. How many days to look back, today counting "
                        f"as 1: 1 is today, 7 the last week. 1 to {MAX_JOURS}. "
                        "Default: 1."
                    ),
                },
            },
            "required": [],
        }

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        args = args if isinstance(args, dict) else {}
        setting = str(getattr(context.cfg, "claude_code_projects_dir", "") or "").strip()
        if not setting:
            debug_log("projectActivity: no projects folder set", "projects")
            return ToolExecutionResult(success=False, reply_text=_NOT_SET)
        root = Path(setting).expanduser()
        if not root.is_dir():
            debug_log("projectActivity: the projects folder does not exist", "projects")
            return ToolExecutionResult(success=False, reply_text=_NO_FOLDER)
        git = _git_executable()
        if not git:
            debug_log("projectActivity: git not found on PATH", "projects")
            return ToolExecutionResult(success=False, reply_text=_NO_GIT)

        projet = str(args.get("projet") or "").strip()
        if projet:
            found = dl.resolve_project(root, projet)
            if found.reason == dl.AMBIGUOUS:
                return ToolExecutionResult(success=False, reply_text=(
                    f"The project could be any of {', '.join(map(_shown, found.candidates))}. "
                    "Ask the user which one."
                ))
            if found.path is None:
                return ToolExecutionResult(success=False, reply_text=(
                    f"There is no project called '{_shown(projet)}'. The projects "
                    f"are: {', '.join(map(_shown, found.candidates)) or 'none'}."
                ))
            projects = [found.path]
        else:
            projects = dl.list_projects(root)
        if not projects:
            debug_log("projectActivity: the folder holds no project", "projects")
            return ToolExecutionResult(success=False, reply_text=_NO_PROJECT)

        zone, zone_name = _zone()
        now = _now(zone)
        jours = _jours(args.get("jours"))
        first_day: date = now.date() - timedelta(days=jours - 1)
        start = datetime(first_day.year, first_day.month, first_day.day, tzinfo=zone)
        debug_log(
            f"projectActivity: from {first_day} ({jours} day(s)), "
            f"{'one project' if projet else f'{len(projects)} projects'}",
            "projects",
        )
        context.user_print("🗂️ Reading the projects' history…")

        began = time.perf_counter()
        deadline = _monotonic() + _READ_WALL_SEC
        env = _git_env(root.resolve())
        read: List[_Activity] = []
        not_repos: List[str] = []
        unread: List[Tuple[str, str]] = []
        for project in projects:
            name = _shown(project.name)
            if _monotonic() >= deadline:
                unread.append((name, _TOO_LONG))
                continue
            if not (project / ".git").exists():
                not_repos.append(name)
                continue
            if dl.holds_yubas_store(context.cfg, project):
                unread.append((name, _HOLDS_STORE))
                continue
            try:
                read.append(_read_project(git, project, env, start, zone))
            except _Unread as why:
                unread.append((name, str(why)))

        changed = sum(1 for a in read if a.changed)
        debug_log(
            f"projectActivity: {len(read)} read, {changed} changed, "
            f"{len(not_repos)} not repositories, {len(unread)} not read, "
            f"{time.perf_counter() - began:.1f}s",
            "projects",
        )
        listing = _listing(read, not_repos, unread)
        if not read:
            context.user_print("  ⚠️ No project's history could be read.")
            return ToolExecutionResult(success=False, reply_text=(
                "No project's history could be read. " + listing.replace("\n", " ")
            ))

        times = zone_name or "the computer's local time"
        label = (
            f"Changes in the user's projects from {spell_day(first_day)} 00:00 "
            f"to now ({now.hour:02d}:{now.minute:02d}), times in {times}"
        )
        text = fence.block(fence.PROJECT_TEXT, label, listing,
                           holder="listing", max_chars=MAX_CHARS)
        context.user_print(
            f"  ✅ Projects read: {changed} of {len(read)} changed in this period."
        )
        return ToolExecutionResult(success=True, reply_text=text)
