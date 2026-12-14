"""Project activity: what changed in the user's projects, read from git.

Read-only by construction: a few git commands per project, with fixed
arguments, that leave the repository as they found it and run no program
its own config names. Only the time and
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
from ...utils.process_tree import kill_tree, release_job, terminate_job, tie_to_this_process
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
# One git command, and the whole reading: a command still running at
# either is stopped with everything it started, and no project is started
# past the second.
_GIT_TIMEOUT_SEC = 10.0
_READ_WALL_SEC = 30.0
# What a stopped command's processes are given to be gone.
_KILL_WAIT_SEC = 5.0

# Whitespace of every kind and the control characters: what could break a
# line or hide in one.
_BREAKS_RE = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")
_WHOLE_NUMBER_RE = re.compile(r"^[+-]?\d+$")
_FIELD_SEP = "\x1f"
# Read from the daemon's own environment, these would point every command
# at one repository, or add config a reading never asked for.
_INHERITED_GIT_VARS = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
    "GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
)
# The config scopes the repository itself writes: its own `.git/config`,
# a worktree's, and the files either includes.
_REPOSITORY_SCOPES = ("local", "worktree")
_FILTER_KEY_RE = re.compile(r"^filter\.(.+)\.(clean|process|smudge|required)$")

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
        name: value for name, value in os.environ.items()
        if name not in _INHERITED_GIT_VARS
        and not name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }
    env.update({
        # `status` refreshes the index file when it can: a write.
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        # A partial clone fetches what it lacks: the network, and the
        # programs the repository names for reaching it.
        "GIT_NO_LAZY_FETCH": "1",
        # Never look above the projects folder for a repository.
        "GIT_CEILING_DIRECTORIES": str(root),
    })
    if os.name == "nt":
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    return env


def _run_git(git: str, project: Path, env: Dict[str, str], deadline: float,
             *args: str) -> str:
    # The reading's deadline bounds each command as well as the next
    # project.
    timeout = min(_GIT_TIMEOUT_SEC, deadline - _monotonic())
    if timeout <= 0:
        raise _Unread(_TOO_LONG)
    argv = [
        git, "-C", str(project),
        # A repository's config can name a program a reading runs: an
        # fsmonitor for `status`, a signature checker for `log`.
        "-c", "core.fsmonitor=false", "-c", "log.showSignature=false",
        "--no-pager", *args,
    ]
    kwargs: Dict[str, Any] = dict(
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env,
    )
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(argv, **kwargs)
    except OSError:
        raise _Unread(_GIT_FAILED) from None
    # On Windows `git` on PATH is often a launcher that runs the real one,
    # which runs a filter: stopping the first alone leaves the others
    # holding the output open.
    job = tie_to_this_process(proc)
    try:
        out, _err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if not terminate_job(job):
            kill_tree(proc)
        try:
            proc.communicate(timeout=_KILL_WAIT_SEC)
        except Exception:
            pass
        raise _Unread(_TOO_LONG) from None
    finally:
        release_job(job)
    if proc.returncode != 0:
        raise _Unread(_GIT_FAILED)
    return out.decode("utf-8", errors="replace")


def _without_its_filters(git, project, env, deadline) -> Dict[str, str]:
    """The environment that reads ``project`` with every filter its own
    config defines switched off.

    `status` passes a file whose times moved through the clean filter its
    attributes name, and the repository can define that filter itself:
    a command run on every reading. The user's own filters, defined
    outside the repository, still run. Listing the config runs nothing.
    """
    out = _run_git(git, project, env, deadline,
                   "config", "--list", "--show-scope", "--name-only", "-z")
    fields = out.split("\0")
    drivers = []
    for scope, name in zip(fields[0::2], fields[1::2]):
        found = _FILTER_KEY_RE.match(name)
        if found and scope in _REPOSITORY_SCOPES and found.group(1) not in drivers:
            drivers.append(found.group(1))
    if not drivers:
        return env
    # Passed as variables rather than `-c`, which would split a driver's
    # name at its first "=".
    pairs = []
    for driver in drivers:
        pairs += [(f"filter.{driver}.clean", ""), (f"filter.{driver}.process", ""),
                  (f"filter.{driver}.required", "false")]
    quiet = dict(env, GIT_CONFIG_COUNT=str(len(pairs)))
    for i, (key, value) in enumerate(pairs):
        quiet[f"GIT_CONFIG_KEY_{i}"] = key
        quiet[f"GIT_CONFIG_VALUE_{i}"] = value
    return quiet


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


def _commits(git, project, env, deadline, start, zone, activity: _Activity) -> None:
    # Newest first already: sorting them by date here would make git walk
    # the whole history of a repository with no commit-graph first.
    out = _run_git(
        git, project, env, deadline,
        "log", "--branches", "--no-merges",
        f"-n{MAX_COMMITS + 1}", "-z", f"--format=%ct{_FIELD_SEP}%B",
    )
    entries = []
    for record in out.split("\0"):
        stamp, _sep, message = record.partition(_FIELD_SEP)
        if not _WHOLE_NUMBER_RE.match(stamp.strip()):
            continue
        try:
            when = datetime.fromtimestamp(int(stamp.strip()), zone)
        except (ValueError, OverflowError, OSError):
            continue  # a date no calendar holds
        entries.append((when, _shown(message.strip().split("\n", 1)[0])))
    entries.sort(key=lambda entry: entry[0], reverse=True)
    if entries:
        activity.last_commit = entries[0][0]
    in_period = [entry for entry in entries if entry[0] >= start]
    activity.commits = in_period[:MAX_COMMITS]
    if len(in_period) > MAX_COMMITS:
        counted = _run_git(
            git, project, env, deadline,
            "rev-list", "--count", "--branches", "--no-merges",
            f"--max-age={int(start.timestamp())}",
        )
        total = int(counted.strip()) if counted.strip().isdigit() else len(in_period)
        activity.more_commits = max(total - MAX_COMMITS, len(in_period) - MAX_COMMITS)


def _files(git, project, env, deadline, start, zone, activity: _Activity) -> None:
    out = _run_git(
        git, project, _without_its_filters(git, project, env, deadline), deadline,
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
            except (OSError, ValueError, OverflowError):
                when = None
        if when is not None and when < start:
            activity.older_files += 1
            continue
        found.append((when, kind, _shown(path)))
    dated = sorted((f for f in found if f[0]), key=lambda f: f[0], reverse=True)
    activity.files = dated + [f for f in found if not f[0]]


def _read_project(git, project: Path, env, deadline, start, zone) -> _Activity:
    activity = _Activity(name=_shown(project.name))
    _commits(git, project, env, deadline, start, zone, activity)
    _files(git, project, env, deadline, start, zone, activity)
    return activity


# ── What comes back ───────────────────────────────────────────────────


def _section(activity: _Activity) -> List[str]:
    lines = [activity.name]
    for when, title in activity.commits:
        lines.append(f"- commit {_stamp(when)}: {title}")
    if activity.more_commits:
        lines.append(f"- {_plural(activity.more_commits, 'more commit')} in this period")
    for when, kind, path in activity.files[:MAX_FILES]:
        at = f" {_stamp(when)}" if when else ""
        lines.append(f"- not committed, {kind}{at}: {path}")
    beyond = activity.files[MAX_FILES:]
    dated = sum(1 for when, _k, _p in beyond if when)
    if dated:
        lines.append(f"- not committed: {_plural(dated, 'more file')} changed in this period")
    if len(beyond) > dated:
        lines.append(f"- not committed: {_plural(len(beyond) - dated, 'more file')} deleted")
    if activity.older_files:
        lines.append(f"- not committed: {_plural(activity.older_files, 'more file')}, "
                     "last changed before this period")
    return lines


def _quiet(activity: _Activity) -> str:
    last = (f"last commit {_day(activity.last_commit)}"
            if activity.last_commit else "no commit")
    if activity.not_committed:
        last += f", {_plural(activity.not_committed, 'file')} not committed"
    return f"{activity.name} ({last})"


_NOT_SHOWN = "- more changes, not shown: the listing was too long"


def _fitted(sections: List[List[str]], budget: int) -> List[str]:
    """The projects' sections within ``budget`` characters, each still
    named: the detail lines are kept in order, most recently active
    project first, and wherever they stop the section says so."""
    reserved = sum(len(section[0]) + len(_NOT_SHOWN) + 2 for section in sections)
    room = budget - reserved
    lines: List[str] = []
    for section in sections:
        lines.append(section[0])
        for line in section[1:]:
            if room < len(line) + 1:
                room = -1
                lines.append(_NOT_SHOWN)
                break
            lines.append(line)
            room -= len(line) + 1
    return lines


def _listing(read: List[_Activity], not_repos: List[str],
             unread: List[Tuple[str, str]]) -> str:
    """Every project read, quiet or not read is named in it: when the
    changes do not fit `MAX_CHARS`, their detail lines give way, never
    the lines naming the others."""
    changed = sorted((a for a in read if a.changed), key=lambda a: a.latest, reverse=True)
    quiet = [a for a in read if not a.changed]
    closing: List[str] = []
    if quiet:
        closing.append("No change in this period: " + ", ".join(_quiet(a) for a in quiet))
    if not_repos:
        closing.append("Not a git repository, not read: " + ", ".join(not_repos))
    if unread:
        closing.append("Not read: " + ", ".join(f"{name} ({why})" for name, why in unread))
    sections = [_section(activity) for activity in changed]
    lines = [line for section in sections for line in section] + closing
    if len("\n".join(lines)) > MAX_CHARS:
        budget = MAX_CHARS - len("\n".join(closing)) - 1
        lines = _fitted(sections, budget) + closing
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
            try:
                if not (project / ".git").exists():
                    not_repos.append(name)
                    continue
                if dl.holds_yubas_store(context.cfg, project):
                    unread.append((name, _HOLDS_STORE))
                    continue
                read.append(_read_project(git, project, env, deadline, start, zone))
            except _Unread as why:
                unread.append((name, str(why)))
            except (OSError, ValueError, OverflowError) as e:
                # A folder he may not open, a date no calendar holds: the
                # error's own words can carry the path, so they stay here.
                debug_log(f"projectActivity: a project not read ({type(e).__name__})",
                          "projects")
                unread.append((name, _GIT_FAILED))

        changed = sum(1 for a in read if a.changed)
        debug_log(
            f"projectActivity: {len(read)} read, {changed} changed, "
            f"{len(read) - changed} quiet, {len(not_repos)} not repositories, "
            f"{len(unread)} not read, {time.perf_counter() - began:.1f}s",
            "projects",
        )
        listing = _listing(read, not_repos, unread)
        if not read:
            context.user_print("  ⚠️ No project's history could be read.")
            return ToolExecutionResult(success=False, reply_text=(
                "No project's history could be read. "
                + ". ".join(listing.splitlines()) + "."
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
