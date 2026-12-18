"""
Jarvis Desktop App - System Tray Application

A cross-platform system tray app for controlling the Jarvis voice assistant.
Supports Windows, Ubuntu (Linux), and macOS.
"""

from __future__ import annotations
import sys
import os
import time

# Fix OpenBLAS threading crash in bundled apps
# Must be set before numpy is imported (via faster-whisper, etc.)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

# Suppress pkg_resources deprecation warning from webrtcvad
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated',
                        category=UserWarning)

# Note: QtWebEngine is not used on macOS bundled apps due to sandbox/bundling issues
# The Memory Viewer opens in the system browser instead (see MemoryViewerWindow)
# and the dashboard is not built at all (see _dashboard_available)

import subprocess
import signal
import psutil
import secrets
import threading
import traceback
import atexit
import html
import webbrowser
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from desktop_app.cuda_recovery import CudaRecoveryAction
    from jarvis.llm import ConversationDestination
from PyQt6.QtWidgets import QApplication, QSystemTrayIcon, QMenu, QMainWindow, QTextEdit, QVBoxLayout, QHBoxLayout, QWidget, QLabel, QDialog, QPushButton
from PyQt6.QtGui import QIcon, QAction, QFont, QTextCursor
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, QObject, QThread, QUrl
from PyQt6.QtNetwork import QNetworkProxy, QNetworkProxyFactory

# Global lock file handle (must remain open for the lock to persist)
_lock_file_handle = None
# Byte offset used for the lock region — deliberately beyond where PID content
# lives (bytes 0–~10) so other processes can still read the PID while the lock
# is held.  Windows msvcrt.locking() creates mandatory locks that block ALL
# access (including reads from other handles) on the locked bytes, so locking
# at byte 0 would make the PID unreadable by a second instance.
_LOCK_OFFSET = 1024

# Try to import WebEngine (optional dependency for embedded memory viewer)
try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWebEngineCore import QWebEnginePage
    HAS_WEBENGINE = True
except ImportError:
    HAS_WEBENGINE = False
    QWebEngineView = None
    QWebEnginePage = None

from jarvis.debug import debug_log
from jarvis.config import default_config_path, _default_db_path, SUPPORTED_CHAT_MODELS, get_supported_model_ids
from jarvis.state import JarvisState, get_jarvis_state
from desktop_app.diary_dialog import DiaryUpdateDialog
from desktop_app.themes import JARVIS_THEME_STYLESHEET
from desktop_app.updater import GITHUB_REPO
from desktop_app.face_widget import FaceWindow


_LOG_SEPARATOR = "─" * 50


def _is_macos_bundle() -> bool:
    """Whether this is a frozen macOS build.

    There QtWebEngine crashes the app the moment a view is shown (sandbox and
    bundling issues), so no ``QWebEngineView`` may be built.
    """
    return sys.platform == 'darwin' and bool(getattr(sys, 'frozen', False))


def _dashboard_available() -> bool:
    """Whether the HUD dashboard, a web view driven over a ``QWebChannel``,
    can be shown. Unlike the memory viewer it has no system-browser fallback:
    the channel to the bridge exists only inside this process."""
    return HAS_WEBENGINE and not _is_macos_bundle()


def _give_qt_no_proxy() -> None:
    """Give Qt no proxy and no system lookup, so the web views look for none.

    QtWebEngine takes its proxy from Qt alone (a profile has no proxy of its
    own), and Qt follows the system by default. Windows' default automatic
    detection then makes Chromium send a DHCP query and a DNS lookup for
    ``wpad`` on the first HTTP load, loopback included. The views show local
    pages only, which Chromium never sends through a proxy, so they lose
    nothing. Nothing else in the process uses Qt networking: the Python HTTP
    clients read their own proxy settings. Runs before the first view loads.
    """
    QNetworkProxyFactory.setUseSystemConfiguration(False)
    QNetworkProxy.setApplicationProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
    debug_log("qt networking given no proxy: web views skip proxy discovery", "desktop")


@dataclass
class OllamaRuntimeOwnership:
    """Tracks whether this desktop session launched the local Ollama runtime."""

    started_by_jarvis: bool = False
    launch_method: str = ""
    process: Optional[subprocess.Popen] = None
    stopped: bool = False


@dataclass(frozen=True)
class RuntimeStatusSnapshot:
    """Current desktop runtime state shown in the tray diagnostics dialog."""

    daemon_state: str
    daemon_mode: str
    daemon_pid: Optional[int]
    ollama_needed: bool
    ollama_running: bool
    ollama_version: Optional[str]
    ollama_owner: str
    ollama_launch_method: str
    low_power_mode: bool
    llm_provider: str
    chat_model: str
    embedding_provider: str
    embedding_model: str
    mcp_count: int


def _daemon_subprocess_env() -> dict:
    """Environment for the daemon child process.

    PYTHONPATH points at ``src`` for source runs. JARVIS_STDIN_IPC tells the
    daemon we own its stdin, so it starts the stdin monitor (chat query-in
    IPC) — without it the daemon treats a non-TTY stdin as "no monitor" on
    non-Windows, and a stray /dev/null would kill it. PYTHONIOENCODING and
    PYTHONUTF8 force UTF-8 stdout/stderr so emojis and Unicode diagnostics
    never crash on Windows codepages.
    """
    env = os.environ.copy()
    src_path = Path(__file__).parent.parent  # Go up to src/
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = str(src_path)
    env["JARVIS_STDIN_IPC"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


# The time a stop gives the daemon for her final diary pass, longer than
# SHUTDOWN_DIARY_TIMEOUT_SEC (45 s) in daemon.py: a subprocess still running
# then is killed; a thread is waited on for three times this, then left.
DAEMON_SHUTDOWN_WAIT_SECONDS = 60

# The repository a source run comes from: the directory above the ``src``
# the daemon is started from (see ``_daemon_subprocess_env``).
_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent.parent
# How often the tray reads the checkout's commit while the daemon runs.
NEW_CODE_CHECK_SECONDS = 30
# How long a daemon that said she is stopping for new code has before she is
# killed. No one waits on that stop, and a healthy one can outrun a stop's
# time by her diary's embedding, so she has what a stopping thread has.
NEW_CODE_STOP_WAIT_SECONDS = 3 * DAEMON_SHUTDOWN_WAIT_SECONDS


def _git(*args: str) -> Optional[subprocess.CompletedProcess]:
    """Run git in the checkout. None outside a git checkout, without git,
    or when git does not answer: reading the checkout never stops her
    starting."""
    root = _CHECKOUT_ROOT
    if not (root / ".git").exists():
        return None
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=creationflags,
        )
    except Exception as exc:
        debug_log(f"git {args[0]} failed in the checkout: {exc}", "desktop")
        return None


def _checkout_revision() -> Optional[str]:
    """The commit the checkout holds, or None when it cannot be read."""
    done = _git("rev-parse", "HEAD")
    if done is None or done.returncode != 0:
        return None
    return done.stdout.strip() or None


def _changed(old: str, new: str, *paths: str) -> bool:
    """Whether the commits from ``old`` to ``new`` change any of ``paths``."""
    done = _git("diff", "--quiet", old, new, "--", *paths)
    return done is not None and done.returncode == 1


def _desktop_app_changed(old: str, new: str) -> bool:
    """Whether the commits from ``old`` to ``new`` change the desktop app."""
    return _changed(old, new, "src/desktop_app")


# What the launch script installs (scripts/run_desktop_app.bat and its
# siblings): a restart installs nothing, so new requirements need a relaunch.
_DEPENDENCY_FILES = ("requirements.txt",)


def _reads_console_token(revision: str) -> bool:
    """Whether her code at ``revision`` reads the secret this app names for
    each launch (``CONSOLE_TOKEN_ENV``). Code that does not would print her
    control lines without it, and this app would follow none of them. A
    search git cannot do counts as reading it, as for the other checks on
    new code."""
    from jarvis.utils.console import CONSOLE_TOKEN_ENV

    done = _git("grep", "-q", "-F", "-e", CONSOLE_TOKEN_ENV, revision, "--", "src/jarvis")
    return not (done is not None and done.returncode == 1)

# What git leaves in the repository while an operation is under way: the
# working tree may then hold conflicts, or a commit that is not the end.
_GIT_OPERATIONS = ("rebase-merge", "rebase-apply", "MERGE_HEAD",
                   "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG")


def _git_operation_in_progress() -> bool:
    """Whether a rebase, merge, cherry-pick, revert or bisect is under way
    in the checkout. Unknown counts as under way."""
    args = []
    for name in _GIT_OPERATIONS:
        args += ["--git-path", name]
    done = _git("rev-parse", *args)
    if done is None or done.returncode != 0:
        return True
    for line in done.stdout.splitlines():
        path = Path(line.strip())
        if not path.is_absolute():
            path = _CHECKOUT_ROOT / path
        if path.exists():
            return True
    return False


def _restart_on_new_code_enabled() -> bool:
    """The ``restart_on_new_code`` setting; an unreadable one counts as off."""
    try:
        from jarvis.config import load_settings

        return bool(load_settings().restart_on_new_code)
    except Exception as exc:
        debug_log(f"could not read restart_on_new_code, treating it as off: {exc}", "desktop")
        return False


def _should_emit_as_log(line: str) -> bool:
    """Whether a daemon output line belongs in the general log viewer.

    Chat IPC is carved out. Its ``complete`` event carries the whole
    assistant reply, which can echo back whatever the user typed, and the
    log window is not covered by the redaction invariant the chat path
    maintains. That holds for a line without the launch's secret too: her
    reply printed by code that does not read the secret is still her reply.
    Diary IPC stays: it carries progress and token deltas the log window
    exists to show.
    """
    from jarvis.daemon import CHAT_IPC_PREFIX

    return not line.startswith(CHAT_IPC_PREFIX)


def _chat_event_line(event_type: str, data) -> str:
    """A ``__CHAT__:`` line as the daemon would print it.

    Bundled mode has no stdout bus, so a daemon callback that must reach a
    window (the chat window, the dashboard) is fed through the same parser
    as a subprocess line.
    """
    import json as _json
    from jarvis.daemon import CHAT_IPC_PREFIX

    return f"{CHAT_IPC_PREFIX}{_json.dumps({'type': event_type, 'data': data})}"



def _collect_runtime_status_snapshot(
    *,
    is_listening: bool,
    is_bundled: bool,
    daemon_process,
    daemon_thread,
    ollama_runtime_ownership: Optional[OllamaRuntimeOwnership],
    settings_loader=None,
    ollama_checker=None,
) -> RuntimeStatusSnapshot:
    """Collect runtime status without mutating desktop or daemon state."""
    if settings_loader is None:
        from jarvis.config import load_settings as settings_loader
    if ollama_checker is None:
        from desktop_app.setup_wizard import check_ollama_server as ollama_checker

    cfg = None
    try:
        cfg = settings_loader()
        ollama_needed, _chat_on_ollama = _ollama_runtime_flags(cfg)
    except Exception as exc:
        debug_log(f"runtime status config load failed: {exc}", "desktop")
        ollama_needed = True

    try:
        ollama_running, ollama_version = ollama_checker()
    except Exception as exc:
        debug_log(f"runtime status Ollama check failed: {exc}", "desktop")
        ollama_running, ollama_version = False, None

    daemon_pid = None
    if is_listening:
        if daemon_process is not None:
            daemon_pid = getattr(daemon_process, "pid", None)
        elif is_bundled and daemon_thread is not None:
            daemon_pid = os.getpid()

    ownership = ollama_runtime_ownership or OllamaRuntimeOwnership()
    if ownership.started_by_jarvis and not ownership.stopped:
        ollama_owner = "Jarvis"
    elif ollama_running:
        ollama_owner = "External"
    else:
        ollama_owner = "None"

    llm_provider = "unknown"
    chat_model = "unknown"
    embedding_provider = "unknown"
    embedding_model = "unknown"
    low_power_mode = False
    mcp_count = 0
    if cfg is not None:
        llm_provider = str(getattr(cfg, "llm_provider", "") or "unknown")
        chat_model = str(getattr(cfg, "llm_chat_model", "") or "unknown")
        embedding_provider = str(
            getattr(cfg, "embedding_provider", "") or llm_provider or "unknown"
        )
        if embedding_provider == "anthropic":
            embedding_provider = "ollama"  # Anthropic serves no embeddings
        embedding_model = str(getattr(cfg, "embedding_model", "") or "unknown")
        low_power_mode = getattr(cfg, "low_power_mode", False) is True
        mcps = getattr(cfg, "mcps", {}) or {}
        mcp_count = len(mcps) if isinstance(mcps, dict) else 0

    return RuntimeStatusSnapshot(
        daemon_state="Listening" if is_listening else "Stopped",
        daemon_mode="bundled" if is_bundled else "subprocess",
        daemon_pid=daemon_pid,
        ollama_needed=ollama_needed,
        ollama_running=ollama_running,
        ollama_version=ollama_version,
        ollama_owner=ollama_owner,
        ollama_launch_method=ownership.launch_method or "n/a",
        low_power_mode=low_power_mode,
        llm_provider=llm_provider,
        chat_model=chat_model,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        mcp_count=mcp_count,
    )


def _format_runtime_status(snapshot: RuntimeStatusSnapshot) -> str:
    """Format a runtime status snapshot for the tray diagnostics dialog."""
    pid = str(snapshot.daemon_pid) if snapshot.daemon_pid is not None else "n/a"
    ollama_running = (
        f"Yes ({snapshot.ollama_version})"
        if snapshot.ollama_running and snapshot.ollama_version
        else "Yes"
        if snapshot.ollama_running
        else "No"
    )
    return "\n".join(
        [
            "🩺 Runtime Status",
            "",
            "🎙️ Assistant",
            f"  State: {snapshot.daemon_state}",
            f"  Mode: {snapshot.daemon_mode}",
            f"  PID: {pid}",
            f"  Low Power Mode: {'On' if snapshot.low_power_mode else 'Off'}",
            "",
            "🦙 Ollama",
            f"  Needed: {'Yes' if snapshot.ollama_needed else 'No'}",
            f"  Running: {ollama_running}",
            f"  Owner: {snapshot.ollama_owner}",
            f"  Launch method: {snapshot.ollama_launch_method}",
            "",
            "🧠 Models",
            f"  Provider: {snapshot.llm_provider}",
            f"  Chat: {snapshot.chat_model}",
            f"  Embeddings: {snapshot.embedding_provider} / {snapshot.embedding_model}",
            "",
            "🔌 MCP",
            f"  Configured servers: {snapshot.mcp_count}",
        ]
    )


def _read_conversation_destination() -> Tuple[Optional["ConversationDestination"], str]:
    """Where the conversation goes, read from the settings now.

    Returns the destination and an empty reason, or None and the name of
    what stopped the settings from being read: never home on a guess.
    Only the exception's type is kept, as its message may quote a value
    from the settings.
    """
    try:
        from jarvis.config import load_settings
        from jarvis.llm import conversation_destination

        return conversation_destination(load_settings()), ""
    except Exception as exc:
        return None, type(exc).__name__


def _either_destination(
    first: "ConversationDestination", second: "ConversationDestination"
) -> "ConversationDestination":
    """Every receiver of either reading, ``first``'s first: home only when
    both are."""
    from jarvis.llm import ConversationDestination

    names = list(first.remote)
    names.extend(name for name in second.remote if name not in names)
    return ConversationDestination(
        remote=tuple(names),
        on_this_computer=first.on_this_computer and second.on_this_computer,
    )


def _conversation_destination_texts(
    where: Optional["ConversationDestination"],
) -> Tuple[str, str]:
    """The tray's menu line and the icon's tooltip for ``where``; None is a
    destination that could not be read."""
    if where is None:
        return ("❔ Conversation: destination unknown",
                "Jarvis: conversation destination unknown")
    if where.remote:
        names = ", ".join(where.remote)
        return (f"☁️ Conversation → {names}", f"Jarvis: conversation → {names}")
    if where.on_this_computer:
        return ("🏠 Conversation stays on this computer",
                "Jarvis: conversation stays on this computer")
    return ("🏠 Conversation stays on your network",
            "Jarvis: conversation stays on your network")


def _stop_owned_ollama_runtime(
    ownership: Optional[OllamaRuntimeOwnership],
    *,
    timeout_sec: float = 5.0,
    command_runner=subprocess.run,
) -> bool:
    """Stop Ollama only when this desktop session launched it.

    Returns True when a stop command was sent, False when there was no owned
    runtime to stop. This is intentionally conservative: a pre-existing
    user-managed Ollama process is left alone.
    """
    if (
        ownership is None
        or not ownership.started_by_jarvis
        or ownership.stopped
    ):
        return False

    stopped = False
    process = ownership.process

    if ownership.launch_method == "macos_app" and sys.platform == "darwin":
        try:
            result = command_runner(
                ["osascript", "-e", 'tell application "Ollama" to quit'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec,
                check=False,
            )
            stopped = True
            if getattr(result, "returncode", 0) != 0:
                debug_log("Ollama AppleScript quit failed, falling back to TERM", "desktop")
                command_runner(
                    ["pkill", "-TERM", "-x", "Ollama"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_sec,
                    check=False,
                )
                command_runner(
                    [
                        "pkill",
                        "-TERM",
                        "-f",
                        "/Applications/Ollama.app/Contents/Resources/ollama serve",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_sec,
                    check=False,
                )
        except Exception as exc:
            debug_log(f"failed to stop owned Ollama.app runtime: {exc}", "desktop")
    elif process is not None:
        try:
            if process.poll() is None:
                process.terminate()
                stopped = True
                try:
                    process.wait(timeout=timeout_sec)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=timeout_sec)
        except Exception as exc:
            debug_log(f"failed to stop owned Ollama serve process: {exc}", "desktop")

    ownership.stopped = stopped
    if stopped:
        debug_log("owned Ollama runtime stopped", "desktop")
    return stopped


def _trim_extension_modules(logs: str) -> str:
    """Shorten the faulthandler 'Extension modules:' line to a brief summary.

    This line typically consumes 1500-2500 chars of module names that rarely
    help with crash diagnosis.  Replacing it frees space for the critical
    'Fatal Python error' header and current-thread stack trace.
    """
    import re
    # Match "Extension modules: mod1, mod2, ... (total: N)\n"
    m = re.search(
        r'^(Extension modules:) [^\n]+\(total: (\d+)\)\s*$',
        logs, re.MULTILINE,
    )
    if m:
        return logs[:m.start()] + f"{m.group(1)} ({m.group(2)} total — trimmed for brevity)\n" + logs[m.end():]

    # Fallback: line without "(total: N)" — just truncate after first few modules
    m = re.search(
        r'^(Extension modules:) (.{80}).+$',
        logs, re.MULTILINE,
    )
    if m:
        return logs[:m.start()] + f"{m.group(1)} {m.group(2)}... (trimmed)\n" + logs[m.end():]

    return logs


def _extract_fatal_section(logs: str) -> str:
    """Extract the 'Fatal Python error' header + current thread stack.

    In faulthandler dumps these lines carry the actual crash cause and
    appear between the fatal error line and the first other thread
    (i.e. the first ``Thread 0x`` header after ``Current thread 0x``).
    Returns "" if not found.
    """
    import re
    # Find "Fatal Python error: ..." line
    m = re.search(r'^Fatal Python error: .+$', logs, re.MULTILINE)
    if not m:
        return ""

    start = m.start()

    # Grab everything up to (but not including) the first "Thread 0x" header.
    # "Current thread 0x..." uses a different prefix so won't match here.
    rest = logs[start:]
    first_other_thread = next(re.finditer(r'^Thread 0x', rest, re.MULTILINE), None)
    if first_other_thread:
        end = start + first_other_thread.start()
    else:
        # No other thread header — take up to 500 chars
        end = start + min(500, len(rest))

    return logs[start:end].rstrip() + "\n"


def _snap_to_line_boundary(text: str) -> str:
    """Advance past a partial first line so truncated output starts cleanly."""
    newline_idx = text.find('\n')
    if newline_idx != -1 and newline_idx < 200:
        return text[newline_idx + 1:]
    return text


def _new_issue_url(title: str, body: str, labels: str) -> str:
    """GitHub's new-issue form on this project's tracker, prefilled.

    Built from the repository the updater reads releases from, so a bug
    report and an update check always address the same project.
    """
    params = urllib.parse.urlencode({
        'title': title,
        'body': body,
        'labels': labels,
    })
    return f"https://github.com/{GITHUB_REPO}/issues/new?{params}"


def _truncate_logs_for_report(logs: str, max_len: int) -> str:
    """Truncate logs keeping init section + recent tail.

    Recent logs are more valuable for debugging, so we preserve the tail.
    The init section (everything up to the last separator line) is kept
    for context (version, platform, configuration info).

    For faulthandler crash dumps, the bulky 'Extension modules:' line is
    trimmed first and the 'Fatal Python error' header + current thread
    stack are preserved as a priority section so the root cause survives
    truncation.
    """
    # Trim the Extension modules line before size check — it wastes ~1700
    # chars of budget on module names that almost never help diagnose a crash.
    if "Extension modules:" in logs:
        logs = _trim_extension_modules(logs)

    if len(logs) <= max_len:
        return logs

    marker = "\n\n... (truncated) ...\n\n"

    # Find the init section: everything up to and including the last separator line
    last_sep = logs.rfind(_LOG_SEPARATOR)
    if last_sep != -1:
        init_end = logs.find('\n', last_sep)
        if init_end == -1:
            init_end = last_sep + len(_LOG_SEPARATOR)
        else:
            init_end += 1  # Include the newline
        init_section = logs[:init_end]
    else:
        # No separator found (e.g. crash logs); skip init preservation
        init_section = ""

    # For faulthandler dumps, extract the fatal error + current thread stack
    # as a second must-keep section (the most diagnostic part of the dump).
    fatal_section = _extract_fatal_section(logs)

    # Cap fatal_section so it never alone exceeds the budget
    fatal_cap = max(0, max_len - len(marker) - 200)  # leave room for tail
    if len(fatal_section) > fatal_cap:
        fatal_section = fatal_section[:fatal_cap].rstrip() + "\n"

    if len(init_section) + len(fatal_section) + len(marker) * 2 >= max_len:
        # Budget too tight — keep fatal section + tail only
        if fatal_section:
            tail_budget = max(0, max_len - len(fatal_section) - len(marker))
            if tail_budget == 0:
                return fatal_section[:max_len]
            tail_part = _snap_to_line_boundary(logs[-tail_budget:])
            return fatal_section + marker + tail_part

        # No fatal section — just keep the tail
        tail_budget = max(0, max_len - len(marker))
        tail_part = _snap_to_line_boundary(logs[-tail_budget:])
        return marker.lstrip() + tail_part

    # Build: init_section + marker + fatal_section + marker + tail
    fixed_parts = init_section + marker + fatal_section
    if fatal_section:
        fixed_parts += marker

    tail_budget = max(0, max_len - len(fixed_parts))
    tail_part = _snap_to_line_boundary(logs[-tail_budget:])

    return fixed_parts + tail_part


def setup_crash_logging():
    """Set up crash logging for the bundled app to capture startup errors."""
    if getattr(sys, 'frozen', False):
        # Running as bundled app - use shared crash path helper
        crash_log, _, _ = get_crash_paths()
        log_file = crash_log
        log_dir = log_file.parent

        try:
            log_dir.mkdir(parents=True, exist_ok=True)

            # Redirect stdout and stderr to log file with line buffering for immediate writes
            # buffering=1 means line-buffered mode (flush on newline)
            log_handle = open(log_file, 'w', encoding='utf-8', buffering=1)
            sys.stdout = log_handle
            sys.stderr = log_handle

            # Enable faulthandler to dump Python traceback on segfaults/aborts
            # This catches SIGSEGV, SIGFPE, SIGABRT, SIGBUS, SIGILL
            import faulthandler
            faulthandler.enable(file=log_handle)

            print(f"=== Jarvis Desktop App Crash Log ===", flush=True)
            print(f"Timestamp: {__import__('datetime').datetime.now()}", flush=True)
            print(f"Platform: {sys.platform}", flush=True)
            print(f"Python: {sys.version}", flush=True)
            print(f"Executable: {sys.executable}", flush=True)
            print(f"Frozen: {getattr(sys, 'frozen', False)}", flush=True)
            print(f"Bundle dir: {getattr(sys, '_MEIPASS', 'N/A')}", flush=True)
            print("=" * 50, flush=True)
            print(f"📁 This log: {log_file}", flush=True)
            if sys.platform == "darwin":
                print(f"📁 System crash reports: ~/Library/Logs/DiagnosticReports/", flush=True)
            elif sys.platform == "win32":
                print(f"📁 Windows Event Viewer: eventvwr.msc → Windows Logs → Application", flush=True)
            print("=" * 50, flush=True)
            print(flush=True)

            return log_file
        except Exception as e:
            # If we can't set up logging, at least try to show a dialog
            return None
    return None


def get_crash_paths() -> tuple[Path, Path, Path]:
    """Get paths for crash log, marker, and previous crash log."""
    from desktop_app.paths import get_log_dir
    log_dir = get_log_dir()

    crash_log = log_dir / "jarvis_desktop_crash.log"
    crash_marker = log_dir / ".crash_marker"
    previous_crash = log_dir / "previous_crash.log"

    return crash_log, crash_marker, previous_crash


def check_previous_crash() -> Optional[str]:
    """
    Check if previous session crashed and return crash details if so.

    Returns crash log content if previous session crashed, None otherwise.
    """
    try:
        crash_log, crash_marker, previous_crash = get_crash_paths()

        if crash_marker.exists():
            # Previous session didn't exit cleanly
            crash_marker.unlink()

            crash_content = None

            # Check for crash log content
            if crash_log.exists():
                content = crash_log.read_text(encoding='utf-8', errors='replace')
                # Only report if there's actual crash info (faulthandler output or errors)
                if 'Fatal' in content or 'Error' in content or 'Traceback' in content:
                    crash_content = content
                    # Save to previous_crash for reference
                    previous_crash.write_text(content, encoding='utf-8')

            return crash_content

        return None
    except Exception:
        return None


def mark_session_started():
    """Mark that a session has started (for crash detection)."""
    try:
        _, crash_marker, _ = get_crash_paths()
        crash_marker.touch()
    except Exception:
        pass


def mark_session_clean_exit():
    """Mark that session exited cleanly (remove crash marker)."""
    try:
        _, crash_marker, _ = get_crash_paths()
        crash_marker.unlink(missing_ok=True)
    except Exception:
        pass


def show_crash_report_dialog(crash_content: str) -> None:
    """
    Show a dialog offering to submit a crash report to GitHub.

    Args:
        crash_content: The crash log content to include in the report.
    """
    try:
        from PyQt6.QtWidgets import (
            QDialog, QVBoxLayout, QHBoxLayout, QLabel,
            QPushButton, QTextEdit
        )
        from PyQt6.QtCore import Qt
        import webbrowser
        import urllib.parse
        from jarvis import get_version

        class CrashReportDialog(QDialog):
            def __init__(self, crash_info: str):
                super().__init__()
                self.crash_info = crash_info
                self.setWindowTitle("🐛 Jarvis Crash Report")
                self.setMinimumSize(600, 450)
                self.setStyleSheet(JARVIS_THEME_STYLESHEET)
                self._setup_ui()

            def _setup_ui(self):
                layout = QVBoxLayout(self)
                layout.setSpacing(16)

                # Header
                header = QLabel("😵 Jarvis crashed in the previous session")
                header.setStyleSheet("font-size: 18px; font-weight: bold; color: #f87171;")
                layout.addWidget(header)

                # Description
                desc = QLabel(
                    "Would you like to report this crash? This helps us fix bugs faster.\n"
                    "The report will open as a GitHub issue (you can review before submitting)."
                )
                desc.setWordWrap(True)
                desc.setStyleSheet("color: #a1a1aa;")
                layout.addWidget(desc)

                # Crash log preview
                preview_label = QLabel("📋 Crash details (will be included in report):")
                preview_label.setStyleSheet("color: #71717a; margin-top: 8px;")
                layout.addWidget(preview_label)

                self.log_preview = QTextEdit()
                self.log_preview.setPlainText(self.crash_info[:3000])  # Limit preview
                self.log_preview.setReadOnly(True)
                self.log_preview.setStyleSheet("""
                    QTextEdit {
                        background-color: #18181b;
                        color: #a1a1aa;
                        font-family: monospace;
                        font-size: 11px;
                        border: 1px solid #27272a;
                        border-radius: 4px;
                    }
                """)
                self.log_preview.setMaximumHeight(200)
                layout.addWidget(self.log_preview)

                # Privacy note
                privacy = QLabel(
                    "ℹ️ No personal data is collected. You control what's submitted via GitHub."
                )
                privacy.setStyleSheet("color: #71717a; font-size: 11px;")
                layout.addWidget(privacy)

                # Buttons
                btn_layout = QHBoxLayout()
                btn_layout.addStretch()

                dismiss_btn = QPushButton("Dismiss")
                dismiss_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #27272a;
                        color: #a1a1aa;
                        border: none;
                        padding: 8px 16px;
                        border-radius: 4px;
                    }
                    QPushButton:hover {
                        background-color: #3f3f46;
                    }
                """)
                dismiss_btn.clicked.connect(self.reject)
                btn_layout.addWidget(dismiss_btn)

                report_btn = QPushButton("📝 Report on GitHub")
                report_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #2563eb;
                        color: white;
                        border: none;
                        padding: 8px 16px;
                        border-radius: 4px;
                        font-weight: bold;
                    }
                    QPushButton:hover {
                        background-color: #3b82f6;
                    }
                """)
                report_btn.clicked.connect(self._open_github_issue)
                btn_layout.addWidget(report_btn)

                layout.addLayout(btn_layout)

            def _open_github_issue(self):
                """Open GitHub issue with crash details pre-filled."""
                try:
                    version = get_version()
                except Exception:
                    version = "unknown"

                # Truncate crash info for URL (GitHub has limits)
                # Keep init lines + recent tail (recent logs are most useful for debugging)
                truncated = _truncate_logs_for_report(self.crash_info, 4000)
                # Escape backtick fences so log content can't break out of the code block
                truncated = truncated.replace('```', '`` `')

                title = "Crash Report"
                body = f"""## Crash Report

**Version:** {version}
**Platform:** {sys.platform}

### Crash Log
```
{truncated}
```

### Steps to Reproduce
(Please describe what you were doing when the crash occurred)

1.
2.
3.

### Additional Context
(Any other relevant information)
"""
                url = _new_issue_url(title, body, 'bug,crash')

                webbrowser.open(url)
                self.accept()

        dialog = CrashReportDialog(crash_content)
        dialog.exec()

    except Exception as e:
        debug_log(f"failed to show crash report dialog: {e}", "desktop")


def check_model_support() -> Optional[str]:
    """
    Check if the configured chat model is officially supported.

    Returns the model name if unsupported, None if supported.
    """
    try:
        from jarvis.config import load_config, DEFAULT_CHAT_MODEL
        config = load_config()
        model = config.get("ollama_chat_model", DEFAULT_CHAT_MODEL)

        # Normalize model name (remove tag if it matches base)
        base_model = model.split(":")[0] if ":" in model else model

        # Check against supported models (also check base name)
        supported_ids = get_supported_model_ids()
        for supported in supported_ids:
            supported_base = supported.split(":")[0]
            if model == supported or base_model == supported_base:
                return None

        return model
    except Exception:
        return None


def show_unsupported_model_dialog(model_name: str) -> bool:
    """
    Show a dialog warning about unsupported model.

    Args:
        model_name: The name of the unsupported model.

    Returns:
        True if user wants to open setup wizard, False to continue anyway.
    """
    try:
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton

        class UnsupportedModelDialog(QDialog):
            def __init__(self, model: str):
                super().__init__()
                self.model = model
                self.open_wizard = False
                self.setWindowTitle("⚠️ Unsupported Model")
                self.setMinimumWidth(500)
                self.setStyleSheet(JARVIS_THEME_STYLESHEET)
                self._setup_ui()

            def _setup_ui(self):
                layout = QVBoxLayout(self)
                layout.setSpacing(16)
                layout.setContentsMargins(24, 24, 24, 24)

                # Header
                header = QLabel("⚠️ Using Unofficial Model")
                header.setStyleSheet("font-size: 18px; font-weight: bold; color: #fbbf24;")
                layout.addWidget(header)

                # Description
                supported_list = ", ".join(sorted(SUPPORTED_CHAT_MODELS))
                desc = QLabel(
                    f"You're using <b>{self.model}</b> which hasn't been tested with Jarvis.\n\n"
                    f"Officially supported models: <b>{supported_list}</b>\n\n"
                    "Other models may work but could have issues with tool calling, "
                    "response formatting, or performance."
                )
                desc.setWordWrap(True)
                desc.setStyleSheet("color: #a1a1aa; line-height: 1.5;")
                desc.setTextFormat(desc.textFormat().RichText)
                layout.addWidget(desc)

                layout.addSpacing(8)

                # Buttons
                btn_layout = QHBoxLayout()
                btn_layout.addStretch()

                continue_btn = QPushButton("Continue Anyway")
                continue_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #27272a;
                        color: #a1a1aa;
                        border: none;
                        padding: 10px 20px;
                        border-radius: 4px;
                    }
                    QPushButton:hover {
                        background-color: #3f3f46;
                    }
                """)
                continue_btn.clicked.connect(self.accept)
                btn_layout.addWidget(continue_btn)

                wizard_btn = QPushButton("🔧 Open Setup Wizard")
                wizard_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #2563eb;
                        color: white;
                        border: none;
                        padding: 10px 20px;
                        border-radius: 4px;
                        font-weight: bold;
                    }
                    QPushButton:hover {
                        background-color: #3b82f6;
                    }
                """)
                wizard_btn.clicked.connect(self._open_wizard)
                btn_layout.addWidget(wizard_btn)

                layout.addLayout(btn_layout)

            def _open_wizard(self):
                self.open_wizard = True
                self.accept()

        dialog = UnsupportedModelDialog(model_name)
        dialog.exec()
        return dialog.open_wizard

    except Exception as e:
        debug_log(f"failed to show unsupported model dialog: {e}", "desktop")
        return False


def get_lock_file_path() -> Path:
    """Get the path to the single-instance lock file."""
    if sys.platform == "darwin":
        lock_dir = Path.home() / "Library" / "Application Support" / "Jarvis"
    elif sys.platform == "win32":
        lock_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Jarvis"
    else:
        lock_dir = Path.home() / ".jarvis"

    lock_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir / "jarvis_desktop.lock"


def get_existing_instance_pid() -> Optional[int]:
    """Read the PID of the existing Jarvis instance from the lock file."""
    lock_file = get_lock_file_path()
    try:
        if lock_file.exists():
            content = lock_file.read_text(encoding="utf-8").strip()
            if content.isdigit():
                return int(content)
    except Exception:
        pass
    return None


def kill_existing_instance(pid: int) -> bool:
    """
    Terminate an existing Jarvis instance by PID.

    Returns True if the process was terminated, False otherwise.
    """
    try:
        process = psutil.Process(pid)
        # Verify it's actually a Jarvis process (safety check)
        proc_name = process.name().lower()
        if "jarvis" not in proc_name and "python" not in proc_name:
            debug_log(f"PID {pid} doesn't look like Jarvis (name: {proc_name}), not killing", "desktop")
            return False

        debug_log(f"Terminating existing Jarvis instance (PID {pid})", "desktop")
        process.terminate()

        # Wait up to 5 seconds for graceful shutdown
        try:
            process.wait(timeout=5)
        except psutil.TimeoutExpired:
            debug_log(f"Process {pid} didn't terminate gracefully, force killing", "desktop")
            process.kill()
            process.wait(timeout=2)

        return True
    except psutil.NoSuchProcess:
        # Process already gone
        return True
    except Exception as e:
        debug_log(f"Failed to kill process {pid}: {e}", "desktop")
        return False


def show_instance_conflict_dialog() -> bool:
    """
    Show a dialog asking the user if they want to kill the existing instance.

    Returns True if the user chose to kill, False to exit.
    Must be called after QApplication is created.
    """
    from PyQt6.QtWidgets import QMessageBox
    from PyQt6.QtGui import QIcon

    msg = QMessageBox()
    msg.setWindowTitle("Jarvis Already Running")
    msg.setText("Another instance of Jarvis is already running.")
    msg.setInformativeText("Would you like to close the existing instance and start a new one?")
    msg.setIcon(QMessageBox.Icon.Question)

    # Add custom buttons
    kill_btn = msg.addButton("Close Existing && Start New", QMessageBox.ButtonRole.AcceptRole)
    exit_btn = msg.addButton("Exit", QMessageBox.ButtonRole.RejectRole)
    msg.setDefaultButton(kill_btn)

    # Apply theme
    from desktop_app.themes import JARVIS_THEME_STYLESHEET
    msg.setStyleSheet(JARVIS_THEME_STYLESHEET)

    msg.exec()

    return msg.clickedButton() == kill_btn


def acquire_single_instance_lock() -> bool:
    """
    Acquire a lock to ensure only one instance of the desktop app runs.

    Returns True if lock acquired (we're the only instance), False otherwise.
    The lock file handle is kept open globally to maintain the lock.
    """
    global _lock_file_handle

    lock_file = get_lock_file_path()

    try:
        # Open in append+read binary mode — does NOT truncate the file.
        # Opening with 'w' would truncate immediately, destroying the existing
        # instance's PID before we even attempt the lock, making it unreadable.
        _lock_file_handle = open(lock_file, 'a+b')

        if sys.platform == "win32":
            # Windows: use msvcrt for file locking.
            # Lock at _LOCK_OFFSET (not byte 0) so the PID content at bytes
            # 0–~10 remains readable by other processes.  msvcrt.locking()
            # creates mandatory locks that block ALL I/O on the locked bytes.
            import msvcrt
            _lock_file_handle.seek(_LOCK_OFFSET)
            try:
                msvcrt.locking(_lock_file_handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                # Lock failed — another instance is running
                _lock_file_handle.close()
                _lock_file_handle = None
                return False
        else:
            # Unix (macOS, Linux): use fcntl for file locking
            import fcntl
            try:
                fcntl.flock(_lock_file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (IOError, OSError):
                # Lock failed - another instance is running
                _lock_file_handle.close()
                _lock_file_handle = None
                return False

        # Lock acquired — overwrite the file with our PID
        _lock_file_handle.seek(0)
        _lock_file_handle.truncate(0)
        _lock_file_handle.write(str(os.getpid()).encode())
        _lock_file_handle.flush()

        # Register cleanup to release lock on exit
        def release_lock():
            global _lock_file_handle
            if _lock_file_handle:
                try:
                    _lock_file_handle.close()
                except Exception:
                    pass
                _lock_file_handle = None

        atexit.register(release_lock)

        return True

    except Exception as e:
        print(f"Warning: Could not acquire single-instance lock: {e}")
        # On any error, allow the app to run (fail open)
        return True


class LogSignals(QObject):
    """Signals for thread-safe log updates."""
    new_log = pyqtSignal(str)
    # A diary event of hers, read on her console after her launch's secret.
    diary_event = pyqtSignal(str)


class LogViewerWindow(QMainWindow):
    """Window for viewing Jarvis logs in real-time."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("📝 Jarvis Logs")
        self.setGeometry(100, 100, 900, 650)

        # Apply theme
        self.setStyleSheet(JARVIS_THEME_STYLESHEET)

        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header row with title on left, button on right
        header_row = QWidget()
        header_row_layout = QHBoxLayout(header_row)
        header_row_layout.setContentsMargins(0, 0, 0, 8)
        header_row_layout.setSpacing(12)

        # Title and subtitle on the left
        title_section = QWidget()
        title_layout = QVBoxLayout(title_section)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(4)

        title = QLabel("📝 Jarvis Logs")
        title.setObjectName("title")
        title.setStyleSheet("font-size: 20px; font-weight: 600; color: #fbbf24;")
        title_layout.addWidget(title)

        subtitle = QLabel("Real-time activity and debug output")
        subtitle.setObjectName("subtitle")
        title_layout.addWidget(subtitle)

        header_row_layout.addWidget(title_section)
        header_row_layout.addStretch()

        # Clear button
        clear_btn = QPushButton("🗑️ Clear")
        clear_btn.setToolTip("Clear all logs")
        clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #27272a;
                color: #fafafa;
                border: 1px solid #3f3f46;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #3f3f46;
                border-color: #f59e0b;
            }
        """)
        clear_btn.clicked.connect(self.clear_logs)
        header_row_layout.addWidget(clear_btn)

        # Report button on the right
        report_btn = QPushButton("🐛 Report Issue")
        report_btn.setToolTip("Report a bug or unexpected behavior on GitHub")
        report_btn.setStyleSheet("""
            QPushButton {
                background-color: #27272a;
                color: #fafafa;
                border: 1px solid #3f3f46;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #3f3f46;
                border-color: #f59e0b;
            }
        """)
        report_btn.clicked.connect(self._report_issue)
        header_row_layout.addWidget(report_btn)

        layout.addWidget(header_row)

        # Create text display for logs with monospace font
        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        mono_font = QFont("JetBrains Mono", 11) if sys.platform == "darwin" else QFont("Consolas", 10)
        mono_font.setStyleHint(QFont.StyleHint.Monospace)
        self.log_display.setFont(mono_font)
        layout.addWidget(self.log_display)

        # Initial message
        self.append_log("🚀 Jarvis Log Viewer Ready\n" + _LOG_SEPARATOR + "\n\n")

    def append_log(self, text: str) -> None:
        """Append text to the log display."""
        self.log_display.moveCursor(QTextCursor.MoveOperation.End)
        self.log_display.insertPlainText(text)
        self.log_display.moveCursor(QTextCursor.MoveOperation.End)

    def clear_logs(self) -> None:
        """Clear all logs."""
        self.log_display.clear()
        self.append_log("🗑️ Logs Cleared\n" + _LOG_SEPARATOR + "\n\n")

    def _report_issue(self) -> None:
        """Open GitHub issue with redacted log contents."""
        from jarvis import get_version
        from jarvis.utils.redact import _REDACTION_RULES

        try:
            version = get_version()
        except Exception:
            version = "unknown"

        # Get all log content and redact sensitive information (preserving line breaks)
        log_content = self.log_display.toPlainText()
        redacted_logs = log_content
        for pattern, repl in _REDACTION_RULES:
            redacted_logs = pattern.sub(repl, redacted_logs)

        # Truncate if too long for URL (GitHub has ~8000 char limit for URLs)
        # Keep init lines + recent tail (recent logs are most useful for debugging)
        redacted_logs = _truncate_logs_for_report(redacted_logs, 5000)
        # Escape backtick fences so log content can't break out of the code block
        redacted_logs = redacted_logs.replace('```', '`` `')

        title = "Bug Report"
        body = f"""## Bug Report

**Version:** {version}
**Platform:** {sys.platform}

### Description
(Please describe what went wrong or what you expected to happen)



### Steps to Reproduce
1.
2.
3.

<details>
<summary>📋 Logs (click to expand)</summary>

```
{redacted_logs}
```

</details>

### Additional Context
(Any other relevant information)
"""
        url = _new_issue_url(title, body, 'bug')

        webbrowser.open(url)


# The memory viewer's server binds this address alone, and the window
# probes, loads and guards it by this address: ``localhost`` would let
# QtWebEngine try ``::1`` first, where the viewer never listens, so
# another program bound to ``[::1]`` on the viewer's port would be shown
# in its place.
_VIEWER_HOST = "127.0.0.1"


def _port_holds_viewer_server(port: int) -> bool:
    """True when whatever answers on `port` identifies as the memory viewer.

    The viewer may already be up (a window opened earlier in the session,
    or a stale server from a crashed launch), and the port may equally
    belong to an unrelated program. The health marker tells them apart.
    The probe talks to loopback directly: no proxy, because a configured
    system proxy cannot reach the user's loopback and would report a
    healthy viewer as foreign; no redirect following, because a listener
    that forwards the probe is not identifying itself and must not turn
    the check into a request to an arbitrary destination; a capped read
    and a 2s timeout, because this runs on the GUI thread.
    """
    import http.client
    import json

    try:
        conn = http.client.HTTPConnection(_VIEWER_HOST, port, timeout=2)
        try:
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            if resp.status != 200:
                debug_log(f"viewer identity check on port {port}: status {resp.status}", "desktop")
                return False
            payload = json.loads(resp.read(4096).decode("utf-8"))
        finally:
            conn.close()
        return payload.get("app") == "jarvis-memory-viewer"
    except Exception as e:
        debug_log(f"viewer identity check failed on port {port}: {e}", "desktop")
        return False


# The embedded viewer navigates only to its own server: ``http`` on
# ``_VIEWER_HOST`` and the viewer's port, so to no other service on the
# machine (Ollama on 11434, say), no other scheme on that address, and no
# other loopback name. Two schemes pass without a host check: ``about:``
# in any frame, for Qt's internal page states, and ``data:`` in the main
# frame alone, because ``setHtml`` is a main-frame navigation to a
# self-contained ``data:text/html`` document (the error page rides it)
# and nothing the viewer shows frames one.
def _is_local_navigation(url, port: int, is_main_frame: bool) -> bool:
    """Whether the embedded memory viewer, served on ``port``, may navigate to ``url``."""
    scheme = (url.scheme() or "").lower()
    if scheme == "about":
        return True
    if scheme == "data":
        return is_main_frame
    return scheme == "http" and url.host() == _VIEWER_HOST and url.port(80) == port


if QWebEnginePage is not None:

    class _LocalOnlyPage(QWebEnginePage):
        """WebEngine page that refuses every navigation, in any frame, to
        anything but the viewer's own server (``http`` on ``_VIEWER_HOST``
        and ``port``), Qt's ``about:`` states, and the main-frame ``data:``
        document the error page rides (``_is_local_navigation``).

        The served page holds the launch token and references no remote
        asset; this makes navigation a property of the view too, so no
        link or injected redirect inside the embedded page can navigate
        the machine to a remote host or to another service on it.
        Subresource requests (fetch, XHR, images) do not pass through
        this guard; that the machine contacts nobody rests on the served
        page referencing no remote URL, which
        tests/test_memory_viewer_offline.py pins.
        """

        def __init__(self, parent, port: int):
            super().__init__(parent)
            self._port = port

        def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
            if _is_local_navigation(url, self._port, is_main_frame):
                return super().acceptNavigationRequest(url, navigation_type, is_main_frame)
            # Scheme, host and port alone: no credentials, path (a data:
            # document's payload), query or fragment.
            parts = QUrl.UrlFormattingOption
            address = url.adjusted(
                parts.RemoveUserInfo | parts.RemovePath | parts.RemoveQuery | parts.RemoveFragment
            ).toString()
            debug_log(f"viewer navigation refused: {address}", "desktop")
            return False

else:
    _LocalOnlyPage = None


class MemoryViewerWindow(QMainWindow):
    """Window for viewing Jarvis memory using embedded web view."""

    MEMORY_VIEWER_PORT = 5050

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🧠 Jarvis Memory")
        self.setGeometry(150, 150, 1200, 900)

        # Apply theme
        self.setStyleSheet(JARVIS_THEME_STYLESHEET)

        self.server_process: Optional[subprocess.Popen] = None
        self.server_thread: Optional[threading.Thread] = None
        self.is_server_running = False

        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        # Determine if we should use embedded WebEngine or browser fallback
        # On macOS bundled apps, QtWebEngine crashes due to sandbox/bundling issues
        # so we use the system browser instead. Windows works fine with WebEngine.
        is_macos_bundle = _is_macos_bundle()
        use_webengine = HAS_WEBENGINE and not is_macos_bundle

        web_view_created = False
        if use_webengine:
            # Use embedded web view - URL will be set in showEvent when window is shown
            try:
                self.web_view = QWebEngineView()
                self.web_view.setPage(_LocalOnlyPage(self.web_view, self.MEMORY_VIEWER_PORT))
                layout.addWidget(self.web_view)
                web_view_created = True
            except Exception as e:
                debug_log(f"failed to create QWebEngineView: {e}", "desktop")
                self.web_view = None

        if not web_view_created:
            # Fallback: show message and open in browser
            self.web_view = None

            fallback_container = QWidget()
            fallback_layout = QVBoxLayout(fallback_container)
            fallback_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

            icon_label = QLabel("🧠")
            icon_label.setStyleSheet("font-size: 64px; background: transparent;")
            icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_layout.addWidget(icon_label)

            title_label = QLabel("Memory Viewer")
            title_label.setStyleSheet("""
                font-size: 24px;
                font-weight: 600;
                color: #fbbf24;
                background: transparent;
                margin-top: 16px;
            """)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_layout.addWidget(title_label)

            if is_macos_bundle:
                fallback_message = "Opening in your default browser..."
            else:
                fallback_message = "PyQt6-WebEngine not installed.\nOpening in your default browser..."

            message_label = QLabel(fallback_message)
            message_label.setStyleSheet("""
                font-size: 14px;
                color: #71717a;
                background: transparent;
                margin-top: 8px;
            """)
            message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_layout.addWidget(message_label)

            layout.addWidget(fallback_container)

    def start_server(self) -> bool:
        """Start the memory viewer Flask server."""
        if self.is_server_running:
            debug_log("memory viewer server already running (skipping start)", "desktop")
            return True

        print("🧠 Starting memory viewer server...", flush=True)

        try:
            # Check if server is already running on the port
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            result = sock.connect_ex((_VIEWER_HOST, self.MEMORY_VIEWER_PORT))
            sock.close()

            if result == 0:
                # Port is occupied. Point the view at the listener only
                # when it identifies as a memory viewer server (a stale
                # instance answers the health marker); a foreign program
                # holding the port gets an error page instead of the
                # window's trust.
                if _port_holds_viewer_server(self.MEMORY_VIEWER_PORT):
                    self.is_server_running = True
                    print(f"   ✓ Server already running on port {self.MEMORY_VIEWER_PORT}", flush=True)
                    debug_log(f"memory viewer server already running on port {self.MEMORY_VIEWER_PORT}", "desktop")
                    return True
                print(f"   ✗ Port {self.MEMORY_VIEWER_PORT} is held by another program", flush=True)
                debug_log(f"port {self.MEMORY_VIEWER_PORT} held by a foreign listener; viewer not started", "desktop")
                return False

            # Check if we're running as a frozen/bundled app
            is_frozen = getattr(sys, 'frozen', False)
            print(f"   → Frozen app: {is_frozen}", flush=True)

            if is_frozen:
                # Bundled app: run Flask server in a thread
                try:
                    from desktop_app.memory_viewer import app as flask_app
                except Exception as import_err:
                    debug_log(f"failed to import memory_viewer: {import_err}", "desktop")
                    return False

                def run_flask_server():
                    try:
                        # Suppress Werkzeug's development server warning in bundled apps
                        import logging
                        logging.getLogger('werkzeug').setLevel(logging.ERROR)

                        # Disable Flask's reloader and debug mode
                        flask_app.run(
                            host=_VIEWER_HOST,
                            port=self.MEMORY_VIEWER_PORT,
                            debug=False,
                            use_reloader=False,
                            threaded=True
                        )
                    except Exception as server_err:
                        debug_log(f"memory viewer server error: {server_err}", "desktop")

                self.server_thread = threading.Thread(target=run_flask_server, daemon=True)
                self.server_thread.start()
                debug_log("memory viewer server started in thread (bundled mode)", "desktop")

                # For bundled mode, use simple wait - Flask thread starts quickly
                # The complex socket polling below is for subprocess mode reliability
                import time
                time.sleep(1)
                self.is_server_running = True
                return True
            else:
                # Development: start server in subprocess
                python_exe = sys.executable

                # Set up environment with PYTHONPATH for source runs
                env = os.environ.copy()
                src_path = Path(__file__).parent.parent  # Go up to src/
                if "PYTHONPATH" in env:
                    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
                else:
                    env["PYTHONPATH"] = str(src_path)

                # Ensure UTF-8 encoding for subprocess (Windows cp1252 can't handle emojis)
                env["PYTHONIOENCODING"] = "utf-8"
                env["PYTHONUTF8"] = "1"

                # Use creationflags to prevent console window popup on Windows
                creationflags = 0
                if sys.platform == 'win32':
                    creationflags = subprocess.CREATE_NO_WINDOW

                print(f"   -> Python: {python_exe}", flush=True)
                print(f"   -> PYTHONPATH: {env.get('PYTHONPATH', 'not set')}", flush=True)

                self.server_process = subprocess.Popen(
                    [python_exe, "-m", "desktop_app.memory_viewer"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    env=env,
                    creationflags=creationflags,
                )
                print(f"   → Subprocess PID: {self.server_process.pid}", flush=True)
                debug_log("memory viewer server started in subprocess (development mode)", "desktop")

            # Wait for server to actually start (with verification)
            import time
            import socket
            max_wait = 5  # seconds
            start_time = time.time()

            print(f"   → Waiting for server (max {max_wait}s)...", flush=True)

            while time.time() - start_time < max_wait:
                # Check if subprocess died
                if self.server_process and self.server_process.poll() is not None:
                    # Process exited - read any error output
                    print(f"   ✗ Subprocess exited with code {self.server_process.returncode}", flush=True)
                    try:
                        stdout, _ = self.server_process.communicate(timeout=1)
                        if stdout:
                            print(f"   → Output:\n{stdout}", flush=True)
                        debug_log(f"memory viewer subprocess exited: {stdout}", "desktop")
                    except Exception as e:
                        print(f"   → Error reading output: {e}", flush=True)
                    self.server_process = None
                    return False

                # Check if server is listening
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                result = sock.connect_ex((_VIEWER_HOST, self.MEMORY_VIEWER_PORT))
                sock.close()

                if result == 0:
                    self.is_server_running = True
                    print(f"   ✓ Server running on port {self.MEMORY_VIEWER_PORT}", flush=True)
                    debug_log(f"memory viewer server confirmed running on port {self.MEMORY_VIEWER_PORT}", "desktop")
                    return True

                time.sleep(0.2)

            # Timeout - server didn't start
            print(f"   ✗ Server failed to start within {max_wait}s", flush=True)
            debug_log(f"memory viewer server failed to start within {max_wait}s", "desktop")
            if self.server_process:
                # Try to get any output
                try:
                    poll_result = self.server_process.poll()
                    print(f"   → Process poll result: {poll_result}", flush=True)
                    self.server_process.terminate()
                    stdout, _ = self.server_process.communicate(timeout=2)
                    if stdout:
                        print(f"   → Server output:\n{stdout}", flush=True)
                        debug_log(f"memory viewer subprocess output: {stdout}", "desktop")
                    else:
                        print("   → No output from server process", flush=True)
                except Exception as e:
                    print(f"   → Error getting output: {e}", flush=True)
                self.server_process = None
            return False

        except Exception as e:
            print(f"   ✗ Exception starting server: {e}", flush=True)
            debug_log(f"failed to start memory viewer server: {e}", "desktop")
            return False

    def stop_server(self) -> None:
        """Stop the memory viewer Flask server."""
        if self.server_process:
            try:
                self.server_process.terminate()
                self.server_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
                self.server_process.wait()
            except Exception as e:
                debug_log(f"error stopping memory viewer server: {e}", "desktop")
            finally:
                self.server_process = None
                self.is_server_running = False

        # Thread-based server (bundled mode) will stop when app exits (daemon thread)
        if self.server_thread:
            self.server_thread = None
            self.is_server_running = False

    def _show_error_page(self, message: str) -> None:
        """Show an error page in the web view, with ``message`` as text."""
        if self.web_view:
            error_html = f"""
            <html>
            <head><style>
                body {{ background: #18181b; color: #e4e4e7; font-family: system-ui;
                       display: flex; justify-content: center; align-items: center;
                       height: 100vh; margin: 0; }}
                .error {{ text-align: center; padding: 40px; }}
                .icon {{ font-size: 64px; margin-bottom: 20px; }}
                h1 {{ color: #fbbf24; margin-bottom: 16px; }}
                p {{ color: #71717a; max-width: 400px; line-height: 1.6; }}
            </style></head>
            <body><div class="error">
                <div class="icon">⚠️</div>
                <h1>Connection Failed</h1>
                <p>{html.escape(message)}</p>
            </div></body>
            </html>
            """
            self.web_view.setHtml(error_html)

    def showEvent(self, event) -> None:
        """Called when window is shown."""
        super().showEvent(event)

        try:
            # Start server when window opens
            if self.start_server():
                if self.web_view:
                    # Set URL and load (URL is set here, not in __init__, to avoid WebEngine crash)
                    self.web_view.setUrl(QUrl(f"http://{_VIEWER_HOST}:{self.MEMORY_VIEWER_PORT}"))
                else:
                    # Open in system browser as fallback
                    import webbrowser
                    webbrowser.open(f"http://{_VIEWER_HOST}:{self.MEMORY_VIEWER_PORT}")
            else:
                # Server failed to start - show error message
                debug_log("memory viewer server failed to start", "desktop")
                self._show_error_page(
                    "The memory viewer server failed to start. "
                    "Check the console output for details."
                )
        except Exception as e:
            debug_log(f"error in memory viewer showEvent: {e}", "desktop")
            self._show_error_page(f"Error: {e}")

    def closeEvent(self, event) -> None:
        """Called when window is closed."""
        # Don't stop the server on close - just hide the window
        # Server will be stopped on app quit
        event.accept()


def _confirmation_payload(action) -> dict:
    """The wire shape of a question, built once for both modes.

    Same fields the daemon puts on the chat bus in subprocess mode, so
    the card and the tray see one shape whichever half is running.
    """
    from jarvis.tools.confirmation import describe_action

    described = describe_action(action.tool, action.args, action.risk)
    return {
        "request_id": action.request_id,
        "tool": action.tool,
        "risk": action.risk,
        "channel": action.channel,
        "origin": action.origin,
        "shown": described.shown,
        "hazards": described.hazards,
        "ttl_sec": action.ttl_sec,
    }


class ConfirmationSignals(QObject):
    """Marshals confirmation callbacks onto the Qt main thread.

    The daemon fires them from a reply-engine worker; touching widgets
    from there would be a crash waiting for the right moment.
    """

    raised = pyqtSignal(dict)
    settled = pyqtSignal(str, str)
    # A routine fires from the runner's own thread, which is neither the
    # reply-engine worker nor the GUI one. A reminder fires from the
    # scheduler's.
    routine_trouble = pyqtSignal(dict)
    reminder_failed = pyqtSignal(dict)


class JarvisSystemTray:
    """System tray application for Jarvis voice assistant."""

    # Restarting for new code (source runs only, desktop_app.spec.md).
    # The checkout's commit when this app was launched: its own code.
    _app_revision: Optional[str] = None
    # The checkout's commit when the running daemon was started.
    _daemon_revision: Optional[str] = None
    # The tray asked the running daemon to stop for new code.
    _new_code_stop_asked: bool = False
    # The tray asked for the app to be relaunched for the running daemon's
    # new code (its requirements changed).
    _relaunch_asked: bool = False
    # The log reader of the running daemon.
    _daemon_reader: Optional[threading.Thread] = None
    # The daemon process that said it is stopping for new code, with when
    # the tray read it (time.monotonic()), set in one assignment by its log
    # reader thread.
    _new_code_stop_said: Optional[tuple] = None
    # The daemon process the tray killed for still running after saying it.
    _new_code_stop_killed: Optional[object] = None

    def __init__(
        self,
        *,
        ollama_runtime_ownership: Optional[OllamaRuntimeOwnership] = None,
    ):
        # Use existing QApplication if available, otherwise create one
        self.app = QApplication.instance()
        if self.app is None:
            self.app = QApplication(sys.argv)
        self.app.setQuitOnLastWindowClosed(False)
        # Before any window: the first web view load would otherwise look
        # for a proxy on the network.
        _give_qt_no_proxy()

        # Initialize state
        self.daemon_process: Optional[subprocess.Popen] = None
        self.daemon_thread: Optional[QThread] = None
        self.is_listening = False
        self.is_bundled = getattr(sys, 'frozen', False)
        self._ollama_runtime_ownership = (
            ollama_runtime_ownership or OllamaRuntimeOwnership()
        )

        # Kill any orphaned Jarvis processes from previous sessions
        self.cleanup_orphaned_processes()

        # Create log viewer window (hidden by default)
        self.log_viewer = LogViewerWindow()
        self.log_signals = LogSignals()
        self.log_signals.new_log.connect(self.log_viewer.append_log)

        # Create memory viewer window (hidden by default)
        self.memory_viewer = MemoryViewerWindow()

        # Create face window (hidden by default)
        self.face_window = FaceWindow()

        # Floating orb, always on top, built at startup and shown on
        # demand (at launch only when the dashboard is unavailable). It reads
        # the shared JarvisState (idle/listening/thinking/speaking) and
        # follows it, so it is the live visual of the assistant during
        # voice without opening the chat window. The chat window embeds
        # its own instance; this is the standalone one.
        self.orb_window = self._build_floating_orb()

        # Create dictation history window (hidden by default)
        from desktop_app.dictation_history import DictationHistoryWindow
        from jarvis.dictation.history import DictationHistory
        self._dictation_history = DictationHistory()
        self.dictation_history_window = DictationHistoryWindow(history=self._dictation_history)

        # Chat window is created lazily on first open (see show_chat). Kept
        # alive for the session once created, same lifecycle as the dictation
        # history window. ``self._chat_submit_fn`` is set when the daemon
        # starts so the window can route queries in subprocess mode.
        self.chat_window = None
        self._chat_submit_fn = None
        self._chat_cancel_fn = None
        self._chat_control_fn = None
        # The HUD dashboard (unified web UI). Created lazily on first open.
        # It submits through its own hook, wired and cleared with the chat
        # window's: in subprocess mode both write to the daemon's stdin, in
        # bundled mode only the dashboard needs one (see _submit_dashboard_bundled).
        self.dashboard_window = None
        self._dashboard_submit_fn = None
        # True for the whole of stop_daemon. The stop keeps the event loop
        # turning while it waits for the diary, so clicks, the status timer
        # and the thread's finished signal all arrive during it; while this
        # is set none of them starts, stops or marks the daemon down.
        self._daemon_stopping = False

        self._wire_chat_signals()

        # Log reader threads
        self.log_reader_threads = []

        # Create system tray icon
        self.tray_icon = QSystemTrayIcon()
        self.update_icon()

        # Create context menu
        self.create_menu()

        # A confirmation notification is the one the user must be able to
        # act on: clicking it opens the card.
        self.tray_icon.messageClicked.connect(self.on_notification_clicked)
        self._confirm_signals = ConfirmationSignals()
        self._confirm_signals.raised.connect(self.on_confirmation_raised)
        self._confirm_signals.settled.connect(self.on_confirmation_settled)
        self._confirm_signals.routine_trouble.connect(self.on_routine_trouble)
        self._confirm_signals.reminder_failed.connect(self.on_reminder_failed)

        # Set up status checking timer
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.check_daemon_status)
        self.status_timer.start(2000)  # Check every 2 seconds

        # A source run restarts the daemon when the checkout gets new code.
        if not self.is_bundled:
            self._app_revision = _checkout_revision()
            self.new_code_timer = QTimer()
            self.new_code_timer.timeout.connect(self._check_for_new_code)
            self.new_code_timer.start(NEW_CODE_CHECK_SECONDS * 1000)

        # Show tray icon
        self.tray_icon.show()

        # The unified HUD dashboard is the primary window: open it at
        # startup so its orb (a canvas animation driven by the same
        # JarvisState), the conversation and the system stats are all
        # there from launch. The standalone QPainter orb is therefore not
        # auto-shown; it stays available on demand via the "🟠 Toggle Orb"
        # tray action. Falls back to the floating orb wherever a web view
        # cannot be shown (no WebEngine, or a frozen macOS build).
        self._show_primary_window()

        # Register cleanup on app exit
        self.app.aboutToQuit.connect(self.cleanup_on_exit)

        # Check for updates on startup (delayed by 5 seconds to not block app startup)
        QTimer.singleShot(5000, self.check_for_updates)

        debug_log("desktop app initialized", "desktop")

    def _wire_chat_signals(self) -> None:
        """Create the main-thread bridges for chat events.

        The daemon answers from worker threads (the log reader in subprocess
        mode, the reply worker in bundled mode), and a widget must be created
        and touched on the Qt main thread. Each bridge's ``line_received``
        signal is a queued connection, so its handler runs on the main thread.
        ``_chat_ipc_signals`` feeds the chat window; ``_dashboard_chat_signals``
        carries a bundled daemon's answers to the dashboard alone.
        """
        from desktop_app.chat_window import ChatIpcSignals

        self._chat_ipc_signals = ChatIpcSignals()
        self._chat_ipc_signals.line_received.connect(self._on_chat_ipc_line)
        self._dashboard_chat_signals = ChatIpcSignals()
        self._dashboard_chat_signals.line_received.connect(self._on_dashboard_chat_line)

    def _show_primary_window(self) -> None:
        """Open the window the app starts with: the dashboard where a web view
        can be shown, the floating orb everywhere else."""
        if _dashboard_available():
            self.show_dashboard()
        else:
            debug_log("dashboard unavailable, showing the floating orb instead", "desktop")
            self.show_orb_window()

    def cleanup_orphaned_processes(self) -> None:
        """Kill any orphaned Jarvis daemon processes from previous sessions."""
        try:
            current_pid = os.getpid()
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                try:
                    cmdline = proc.info.get('cmdline', [])
                    if cmdline and 'jarvis.main' in ' '.join(cmdline):
                        # This is a Jarvis daemon process
                        if proc.pid != current_pid:
                            debug_log(f"killing orphaned jarvis process: {proc.pid}", "desktop")
                            proc.terminate()
                            try:
                                proc.wait(timeout=2)
                            except psutil.TimeoutExpired:
                                proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception as e:
            debug_log(f"error cleaning up orphaned processes: {e}", "desktop")

    def cleanup_on_exit(self) -> None:
        """Cleanup when app is exiting."""
        debug_log("cleaning up on exit", "desktop")
        # Close the floating orb so its render timer + hotkey listener
        # are torn down cleanly before the app quits.
        if getattr(self, "orb_window", None) is not None:
            try:
                self.orb_window.close()
            except Exception as e:
                debug_log(f"error closing orb window on exit: {e}", "desktop")
        if self.is_listening:
            self.stop_daemon()
        # Stop memory viewer server
        if hasattr(self, 'memory_viewer'):
            self.memory_viewer.stop_server()
        # Safety net: a daemon process still here after the stop above, because
        # that stop failed, was refused during another one, or was never asked
        # for (is_listening already False), is ended now.
        if self.daemon_process:
            try:
                if self._daemon_stopping:
                    # A termination signal runs this from inside a stop's
                    # wait, where the stop above is refused. Ask the daemon
                    # to exit as that stop does, by closing its stdin, so
                    # she still writes her diary.
                    debug_log("exit during a stop: asking the daemon to exit", "desktop")
                    try:
                        if self.daemon_process.stdin:
                            self.daemon_process.stdin.close()
                    except Exception:
                        pass
                else:
                    self.daemon_process.terminate()
                try:
                    # Long enough for the diary pass to complete
                    self.daemon_process.wait(timeout=DAEMON_SHUTDOWN_WAIT_SECONDS)
                except subprocess.TimeoutExpired:
                    self.daemon_process.kill()
                    self.daemon_process.wait()
            except Exception as e:
                debug_log(f"error during exit cleanup: {e}", "desktop")
        _stop_owned_ollama_runtime(self._ollama_runtime_ownership)

    def create_menu(self) -> None:
        """Create the system tray context menu."""
        self.menu = QMenu()

        # Toggle listening action
        self.toggle_action = QAction("▶️ Start Listening")
        self.toggle_action.triggered.connect(self.toggle_listening)
        self.menu.addAction(self.toggle_action)

        # Fast stop action
        self.quick_stop_action = QAction("⚡ Stop Now (Skip Diary)")
        self.quick_stop_action.setEnabled(False)
        self.quick_stop_action.triggered.connect(self.quick_stop_daemon)
        self.menu.addAction(self.quick_stop_action)

        # A waiting question, above everything else: it is the only entry
        # here that something is blocked on, and for a destructive action
        # it is the only way to answer at all.
        self._build_confirmation_action()
        self.menu.addAction(self.confirmation_action)

        self.menu.addSeparator()

        # View logs action
        self.logs_action = QAction("📝 View Logs")
        self.logs_action.triggered.connect(self.show_log_viewer)
        self.menu.addAction(self.logs_action)

        # Memory viewer action
        self.memory_action = QAction("🧠 Memory Viewer")
        self.memory_action.triggered.connect(self.show_memory_viewer)
        self.menu.addAction(self.memory_action)

        # Dictation history action
        self.dictation_history_action = QAction("🎙️ Dictation History")
        self.dictation_history_action.triggered.connect(self.show_dictation_history)
        self.menu.addAction(self.dictation_history_action)

        # Dashboard (unified HUD) action — the primary interface.
        if _dashboard_available():
            self.dashboard_action = QAction("🖥️ Dashboard")
            self.dashboard_action.triggered.connect(self.show_dashboard)
            self.menu.addAction(self.dashboard_action)

        # Chat window action
        self.chat_action = QAction("💬 Chat")
        self.chat_action.triggered.connect(self.show_chat)
        self.menu.addAction(self.chat_action)

        # Face window action
        self.face_action = QAction("👤 Show Face")
        self.face_action.triggered.connect(self.show_face_window)
        self.menu.addAction(self.face_action)

        # Floating orb toggle (only when the orb stack is available)
        if self.orb_window is not None:
            self.orb_action = QAction("🟠 Toggle Orb")
            self.orb_action.triggered.connect(self.toggle_orb_window)
            self.menu.addAction(self.orb_action)

        # Setup wizard action
        self.setup_wizard_action = QAction("🔧 Setup Wizard")
        self.setup_wizard_action.triggered.connect(self.show_setup_wizard)
        self.menu.addAction(self.setup_wizard_action)

        # Settings action
        self.settings_action = QAction("⚙️ Settings")
        self.settings_action.triggered.connect(self.show_settings)
        self.menu.addAction(self.settings_action)

        # Runtime diagnostics action
        self.runtime_status_action = QAction("🩺 Runtime Status")
        self.runtime_status_action.triggered.connect(self.show_runtime_status)
        self.menu.addAction(self.runtime_status_action)

        # Check for updates action
        self.check_updates_action = QAction("🔄 Check for Updates")
        self.check_updates_action.triggered.connect(lambda: self.check_for_updates(show_no_update_dialog=True))
        self.menu.addAction(self.check_updates_action)

        # Reinstall GPU libraries (Windows + NVIDIA only). Only added when
        # the bundled install script is present and an NVIDIA driver was
        # detected; otherwise the action would be a dead button.
        self._maybe_add_cuda_recovery_action()

        self.menu.addSeparator()

        # Open directories actions
        self.open_config_action = QAction("📁 Open Config Directory")
        self.open_config_action.triggered.connect(self.open_config_directory)
        self.menu.addAction(self.open_config_action)

        self.open_data_action = QAction("💾 Open Data Directory")
        self.open_data_action.triggered.connect(self.open_data_directory)
        self.menu.addAction(self.open_data_action)

        self.menu.addSeparator()

        # Status action (non-clickable)
        self.status_action = QAction("⚪ Status: Stopped")
        self.status_action.setEnabled(False)
        self.menu.addAction(self.status_action)
        self._attach_conversation_destination(self.menu)

        self.menu.addSeparator()

        # Quit action
        self.quit_action = QAction("🚪 Quit")
        self.quit_action.triggered.connect(self.quit_app)
        self.menu.addAction(self.quit_action)

        self.tray_icon.setContextMenu(self.menu)

    def _attach_conversation_destination(self, menu: QMenu) -> None:
        """Put the line saying where the conversation goes into ``menu``,
        read it now and each time the menu opens (see "Where the
        Conversation Goes" in the spec)."""
        self.conversation_destination_action = QAction("")
        self.conversation_destination_action.setEnabled(False)
        menu.addAction(self.conversation_destination_action)
        menu.aboutToShow.connect(self._refresh_conversation_destination)
        self._conversation_destination_at_start = None
        self._conversation_destination_shown = None
        self._refresh_conversation_destination()

    def _refresh_conversation_destination(self) -> None:
        """Bring the destination line and the icon's tooltip in line with
        where the conversation can go.

        Stopped, that is what her next start will read. While she listens
        it is every receiver of what she read at her start and of what the
        settings say now: she reads them once, as she starts, but a reading
        taken as she started may come before hers, and the Memory Viewer's
        passes read the settings when they are clicked.
        """
        where, reason = _read_conversation_destination()
        at_start = self._conversation_destination_at_start
        if self.is_listening and at_start is not None:
            started_where, started_reason = at_start
            if started_where is None:
                where, reason = None, started_reason
            elif where is not None:
                where = _either_destination(started_where, where)
            else:
                where, reason = started_where, ""
        line, tooltip = _conversation_destination_texts(where)
        self.conversation_destination_action.setText(line)
        self.tray_icon.setToolTip(tooltip)
        if line != self._conversation_destination_shown:
            self._conversation_destination_shown = line
            why = f" ({reason})" if reason else ""
            debug_log(f"conversation destination: {line}{why}", "desktop")

    def _maybe_add_cuda_recovery_action(self) -> None:
        """Add the GPU-libraries reinstall action to the tray menu, when applicable."""
        try:
            from desktop_app.cuda_recovery import cuda_recovery_action
        except Exception as e:
            debug_log(f"cuda recovery import failed: {e}", "desktop")
            return

        # In bundled mode the script lives next to the executable; in dev
        # runs it lives at installer/windows/install_cuda.ps1.
        if getattr(sys, "frozen", False):
            install_root = Path(sys.executable).parent
        else:
            install_root = Path(__file__).resolve().parents[2] / "installer" / "windows"

        action_spec = cuda_recovery_action(install_root=install_root)
        if action_spec is None:
            return

        self.cuda_recovery_action = QAction(action_spec.label)
        self.cuda_recovery_action.triggered.connect(
            lambda: self._run_cuda_recovery(action_spec)
        )
        self.menu.addAction(self.cuda_recovery_action)

    def _run_cuda_recovery(self, action_spec: "CudaRecoveryAction") -> None:
        """Confirm with the user, then launch the recovery script with UAC."""
        from desktop_app.cuda_recovery import run_action
        from PyQt6.QtWidgets import QMessageBox

        reply = QMessageBox.question(
            None,
            "Reinstall GPU libraries",
            (
                "This will download cuBLAS and cuDNN (~1.1 GB) and install them "
                "into the Jarvis program folder. You'll see a UAC prompt. "
                "Continue?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        ok = run_action(action_spec)
        if not ok:
            QMessageBox.warning(
                None,
                "Reinstall GPU libraries",
                (
                    "Could not launch the installer. If you dismissed the UAC "
                    f"prompt, try again. See the log at\n{action_spec.target_dir / 'install.log'}"
                ),
            )
            return

        QMessageBox.information(
            None,
            "Reinstall GPU libraries",
            (
                "The CUDA installer is running. Once it finishes, restart "
                f"Jarvis to use GPU acceleration. See {action_spec.target_dir / 'install.log'} "
                "for details."
            ),
        )

    def show_setup_wizard(self) -> None:
        """Show the setup wizard window."""
        from desktop_app.setup_wizard import SetupWizard
        from PyQt6.QtWidgets import QWizard

        # The wizard stops and restarts the daemon around itself; with a
        # stop already in progress its restart would fight that stop. The
        # tray entry is disabled meanwhile, this covers any other caller.
        if self._daemon_stopping:
            debug_log("setup wizard refused: a stop is in progress", "desktop")
            return

        # Remember if daemon was running before wizard
        was_listening = self.is_listening

        # Stop daemon while setup wizard is open (to allow changes to take effect)
        if was_listening:
            self.stop_daemon()

        # Face should look asleep while wizard is open (daemon isn't running)
        get_jarvis_state().set_state(JarvisState.ASLEEP)

        wizard = SetupWizard()
        result = wizard.exec()
        # Its pages save as they go, so even a cancelled wizard may have
        # changed what the dashboard shows and where the conversation goes.
        self._reload_dashboard_settings()
        self._refresh_conversation_destination()

        # Restart daemon after wizard completes (finished or cancelled)
        # This ensures any config changes (model selection, etc.) are applied
        # For first-time users: daemon wasn't running, so we start it
        # For existing users: restart to apply changes
        if result == QWizard.DialogCode.Accepted or was_listening:
            self.start_daemon()

    def show_settings(self) -> None:
        """Show the settings window."""
        from desktop_app.settings_window import SettingsWindow
        from PyQt6.QtWidgets import QMessageBox

        dialog = SettingsWindow()
        result = dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            self._reload_dashboard_settings()
            self._refresh_conversation_destination()

        # Saved while a stop is in progress (Settings stays reachable during
        # it, from the tray and from the dashboard's gear): she is going
        # down anyway and reads the new settings at her next start. A
        # notification, not a dialog: a dialog opened here would hold the
        # stop, which waits below it, until it was dismissed.
        if result == QDialog.DialogCode.Accepted and self._daemon_stopping:
            debug_log("settings saved during a stop: no restart offered", "desktop")
            self.tray_icon.showMessage(
                "⚙️ Settings Saved",
                "Jarvis is stopping; they apply the next time she starts",
                QSystemTrayIcon.MessageIcon.Information,
                4000,
            )
            return

        # If settings were saved and daemon is running, offer to restart
        if result == QDialog.DialogCode.Accepted and self.is_listening:
            reply = QMessageBox.question(
                None, "🔄 Restart?",
                "Settings saved. Restart Jarvis now to apply changes?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_daemon()
                self.start_daemon()

    def _reload_dashboard_settings(self) -> None:
        """The settings were saved: the dashboard, once built, reads them
        again, shown or hidden (a closed dashboard is only hidden and its
        weather timer keeps running). So its weather stops when location is
        turned off, and starts without a restart when it is turned on. The
        dashboard runs in this process, so it needs no daemon restart."""
        dashboard = getattr(self, "dashboard_window", None)
        if dashboard is not None:
            dashboard.reload_settings()

    def collect_runtime_status(self) -> RuntimeStatusSnapshot:
        """Collect current runtime state for the tray diagnostics dialog."""
        return _collect_runtime_status_snapshot(
            is_listening=self.is_listening,
            is_bundled=self.is_bundled,
            daemon_process=self.daemon_process,
            daemon_thread=self.daemon_thread,
            ollama_runtime_ownership=self._ollama_runtime_ownership,
        )

    def show_runtime_status(self) -> None:
        """Show a compact diagnostic summary of Jarvis' active runtime."""
        from PyQt6.QtWidgets import QMessageBox

        snapshot = self.collect_runtime_status()
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setWindowTitle("Runtime Status")
        msg.setText("🩺 Runtime Status")
        msg.setInformativeText(_format_runtime_status(snapshot))
        msg.setStyleSheet(JARVIS_THEME_STYLESHEET)
        msg.exec()

    def check_for_updates(self, show_no_update_dialog: bool = False) -> None:
        """Check for available updates.

        Args:
            show_no_update_dialog: If True, shows a dialog even when no update is available.
                That is the user asking from the tray menu; a check with no dialog to
                show is the automatic one at startup, which ``update_check_enabled`` can
                switch off.
        """
        from desktop_app.updater import check_for_updates, is_frozen
        from desktop_app.update_dialog import (
            UpdateAvailableDialog,
            UpdateProgressDialog,
            show_no_update_dialog as show_no_update,
            show_update_error_dialog,
        )

        # Only check for updates if running as bundled app
        if not is_frozen():
            if show_no_update_dialog:
                from PyQt6.QtWidgets import QMessageBox
                msg = QMessageBox()
                msg.setIcon(QMessageBox.Icon.Information)
                msg.setWindowTitle("Updates")
                msg.setText("Auto-update is only available in the bundled desktop app.")
                msg.setInformativeText("You're running from source. Use git pull to update.")
                msg.setStyleSheet(JARVIS_THEME_STYLESHEET)
                msg.exec()
            return

        try:
            status = check_for_updates(automatic=not show_no_update_dialog)

            if status.error:
                debug_log(f"Update check failed: {status.error}", "desktop")
                if show_no_update_dialog:
                    show_update_error_dialog(status.error)
                return

            if status.update_available and status.latest_release:
                # Show update available dialog
                dialog = UpdateAvailableDialog(status)
                if dialog.exec() == QDialog.DialogCode.Accepted:
                    # User chose to update - create callback to save diary before install
                    def save_session_before_update():
                        """Stop daemon and save diary before update installation."""
                        if self.is_listening:
                            debug_log("Saving session before update...", "updater")
                            self.stop_daemon(show_diary_dialog=True)

                    progress_dialog = UpdateProgressDialog(
                        status.latest_release,
                        pre_install_callback=save_session_before_update,
                    )
                    progress_dialog.show()
                    progress_dialog.start_download()

                    result = progress_dialog.exec()
                    if result == QDialog.DialogCode.Accepted:
                        # Update successful, exit app (diary already saved via pre_install_callback)
                        self.quit_app(skip_diary=True)
            elif show_no_update_dialog:
                show_no_update(status.current_version)

        except Exception as e:
            debug_log(f"Update check error: {e}", "desktop")
            if show_no_update_dialog:
                show_update_error_dialog(str(e))

    def show_log_viewer(self) -> None:
        """Show the log viewer window and bring it to front."""
        self.log_viewer.show()
        self.log_viewer.raise_()
        self.log_viewer.activateWindow()

    def show_memory_viewer(self) -> None:
        """Show the memory viewer window and bring it to front."""
        self.memory_viewer.show()
        self.memory_viewer.raise_()
        self.memory_viewer.activateWindow()

    def show_dictation_history(self) -> None:
        """Show the dictation history window and bring it to front."""
        self.dictation_history_window.show()
        self.dictation_history_window.raise_()
        self.dictation_history_window.activateWindow()

    # --- Confirmation -----------------------------------------------------
    #
    # A destructive action can be approved by a click and by nothing else.
    # If the user is across the room with every window closed, they hear
    # the question and — without the tray — have no way to answer it: it
    # expires, the thing they asked for never happens, and nothing says
    # why. The tray is the only surface that is always there.

    def _route_confirmation_line(self, line: str) -> None:
        """Feed a ``__CHAT__:`` confirmation event to the tray.

        Subprocess mode only: bundled mode reaches the tray through the
        daemon's callbacks instead. Already on the Qt main thread — the
        log reader marshals through a signal before getting here.
        """
        try:
            from jarvis.daemon import CHAT_IPC_PREFIX

            if not line.startswith(CHAT_IPC_PREFIX):
                return
            import json as _json

            event = _json.loads(line[len(CHAT_IPC_PREFIX):])
            data = event.get("data") or {}
            if event.get("type") == "confirm":
                self.on_confirmation_raised(data)
            elif event.get("type") == "confirm_settled":
                self.on_confirmation_settled(
                    str(data.get("request_id") or ""), str(data.get("outcome") or ""),
                )
            elif event.get("type") == "routine_trouble":
                self.on_routine_trouble(data)
            elif event.get("type") == "reminder_failed":
                self.on_reminder_failed(data)
        except Exception as exc:
            debug_log(f"confirmation line not routed to tray: {exc}", "desktop")

    def on_routine_trouble(self, data: dict) -> None:
        """A morning that did not work.

        Only these reach the tray. One that ran and wrote its page is
        already delivered — the page is the delivery — and a balloon
        every day at 07:00 is one people learn to dismiss unread.

        The name and the reason, never the write-up: a notification lands
        on a lock screen and in a system log, which is the same reason
        the confirmation one carries the tool name and nothing else.
        """
        from PyQt6.QtWidgets import QSystemTrayIcon

        nom = str((data or {}).get("nom") or "?")
        raison = str((data or {}).get("raison") or "")
        arretee = bool((data or {}).get("arretee"))
        try:
            self.tray_icon.showMessage(
                f"Routine « {nom} » arrêtée" if arretee
                else f"Routine « {nom} » sans résultat",
                raison,
                QSystemTrayIcon.MessageIcon.Warning if arretee
                else QSystemTrayIcon.MessageIcon.Information,
                10000,
            )
        except Exception as exc:
            debug_log(f"routine notification failed: {exc}", "desktop")

    def on_reminder_failed(self, data: dict) -> None:
        """A promise nothing could say.

        This is the one failure the whole reminders subsystem exists to
        prevent, so it must not end in a ledger row nobody opens. The
        text goes in: unlike a tool call, a reminder *is* the sentence the
        user asked to hear, and a notification saying only "a reminder
        failed" leaves them no way to know which promise was dropped.
        """
        from PyQt6.QtWidgets import QSystemTrayIcon

        texte = str((data or {}).get("texte") or "")
        quand = str((data or {}).get("due_local") or "").replace("T", " à ")
        raison = str((data or {}).get("raison") or "")
        try:
            self.tray_icon.showMessage(
                "Un rappel n'a pas pu être dit",
                f"{quand} — {texte}\n{raison}" if quand else f"{texte}\n{raison}",
                QSystemTrayIcon.MessageIcon.Warning,
                15000,
            )
        except Exception as exc:
            debug_log(f"reminder notification failed: {exc}", "desktop")

    def _build_confirmation_action(self) -> None:
        """The menu entry for a waiting question. Hidden until there is one."""
        from PyQt6.QtGui import QAction

        self.confirmation_action = QAction("🙋 Permission demandée")
        self.confirmation_action.setVisible(False)
        # Resolved at click time rather than bound now, so the entry
        # always opens whatever `show_chat` currently is.
        self.confirmation_action.triggered.connect(lambda *_: self.show_chat())
        self._pending_confirmation = None

    def on_confirmation_raised(self, data: dict) -> None:
        """A question is waiting. Make it reachable from anywhere."""
        request_id = (data or {}).get("request_id")
        if not isinstance(request_id, str) or not request_id:
            return
        tool = str((data or {}).get("tool") or "")
        self._pending_confirmation = data

        self.confirmation_action.setText(f"🙋 Autoriser {tool} ?")
        self.confirmation_action.setVisible(True)

        try:
            from PyQt6.QtWidgets import QSystemTrayIcon

            # The tool name and nothing else: a notification lands on a
            # lock screen and in a system log, and the arguments belong on
            # the card where the decision is made.
            self.tray_icon.showMessage(
                "Yuba demande ta permission",
                f"{tool} attend ta décision.",
                QSystemTrayIcon.MessageIcon.Warning,
                10000,
            )
        except Exception as exc:
            debug_log(f"confirmation notification failed: {exc}", "desktop")

        # Bundled mode has no stdout bus between the two halves, so an
        # open window is fed directly. In subprocess mode the same line
        # already reached it through `process_ipc_line`, so this is
        # skipped rather than re-rendering the card it is already showing.
        window = self.chat_window
        if window is not None and getattr(window, "_pending_request_id", None) != request_id:
            try:
                window._show_confirmation(data)
            except Exception as exc:
                debug_log(f"confirmation not shown in chat: {exc}", "desktop")

    def on_confirmation_settled(self, request_id: str, outcome: str) -> None:
        """The question is over. A menu entry offering to answer one
        nobody is asking is worse than none."""
        pending = self._pending_confirmation or {}
        if pending.get("request_id") != request_id:
            return
        self._pending_confirmation = None
        self.confirmation_action.setVisible(False)
        if self.chat_window is not None:
            try:
                self.chat_window._settle_confirmation(
                    {"request_id": request_id, "outcome": outcome}
                )
            except Exception as exc:
                debug_log(f"confirmation settle not shown: {exc}", "desktop")

    def on_notification_clicked(self) -> None:
        """Open the card when the user acts on the notification."""
        if self._pending_confirmation is None:
            return
        self.show_chat()

    def show_chat(self) -> None:
        """Show the text chat window (created lazily on first open)."""
        if self.chat_window is None:
            self._create_chat_window()
        else:
            self.chat_window.set_daemon_hooks(**self._chat_hooks())
            self.chat_window.set_daemon_status(self._chat_daemon_status())
        if self.chat_window.isMinimized():
            self.chat_window.showNormal()
        else:
            self.chat_window.show()
        self.chat_window.raise_()
        self.chat_window.activateWindow()

    def show_dashboard(self) -> None:
        """Show the unified HUD dashboard (created lazily on first open).

        It talks to the same daemon as the chat window and the voice path,
        so voice, text and the dashboard are one conversation.
        """
        if not _dashboard_available():
            return
        if self.dashboard_window is None:
            from desktop_app.dashboard_window import DashboardWindow
            self.dashboard_window = DashboardWindow(
                submit_fn=self._dashboard_submit_fn, open_settings=self.show_settings
            )
        else:
            self.dashboard_window.set_submit_fn(self._dashboard_submit_fn)
        self.dashboard_window.show()
        self.dashboard_window.raise_()
        self.dashboard_window.activateWindow()

    def _chat_daemon_status(self) -> str:
        """The daemon's lifecycle as a chat window shows it. During a stop
        she is still listening until the daemon exits, but takes no message."""
        if self._daemon_stopping:
            return "stopping"
        return "running" if self.is_listening else "stopped"

    def _create_chat_window(self) -> None:
        """Create the chat window, showing the daemon's current lifecycle."""
        from desktop_app.chat_window import ChatWindow

        status = self._chat_daemon_status()
        self.chat_window = ChatWindow(
            daemon_available=status == "running", **self._chat_hooks()
        )
        if status == "stopping":
            self.chat_window.set_daemon_status(status)

    def _set_chat_daemon_status(self, status: str) -> None:
        """Update an existing chat window with daemon lifecycle state."""
        # Keep the dashboard's submit callable in sync too: it reaches the
        # same daemon, by its own route. getattr for the same reason as in
        # _on_chat_ipc_line: no dashboard must never block the chat window.
        dashboard = getattr(self, "dashboard_window", None)
        if dashboard is not None:
            dashboard.set_submit_fn(self._dashboard_submit_fn)
        if self.chat_window is None:
            return
        self.chat_window.set_daemon_hooks(**self._chat_hooks())
        self.chat_window.set_daemon_status(status)

    def _clear_chat_hooks(self) -> None:
        """Clear daemon submission, cancellation, and control handlers."""
        self._chat_submit_fn = None
        self._chat_cancel_fn = None
        self._chat_control_fn = None
        self._dashboard_submit_fn = None
        try:
            from desktop_app.chat_window import set_decision_writer
            set_decision_writer(None)
        except Exception:
            pass

    def _chat_hooks(self) -> dict:
        """The window's three daemon hooks as one unit: they share a lifecycle."""
        return {
            "submit_fn": self._chat_submit_fn,
            "cancel_fn": self._chat_cancel_fn,
            "control_fn": self._chat_control_fn,
        }

    # --- Subprocess stdin bus ------------------------------------------
    #
    # In subprocess mode the chat window cannot call the daemon, so each of
    # its hooks writes one line to the daemon's stdin. Every method reads
    # ``self.daemon_process`` when called: the hooks are cleared when a
    # daemon goes away and wired again when one starts.

    def _write_daemon_stdin(self, line: str, what: str) -> bool:
        """Write one line to the daemon subprocess's stdin.

        Returns False when the pipe is gone (the daemon died or is
        restarting); each caller decides what that means for its channel.
        """
        try:
            self.daemon_process.stdin.write(line + "\n")
            self.daemon_process.stdin.flush()
            return True
        except Exception as exc:
            debug_log(f"chat stdin {what} failed: {exc}", "desktop")
            return False

    def _submit_chat_subprocess(self, text: str) -> None:
        import json as _json
        from jarvis.daemon import CHAT_QUERY_IPC_PREFIX

        line = f"{CHAT_QUERY_IPC_PREFIX}{_json.dumps({'text': text})}"
        if self._write_daemon_stdin(line, "submit"):
            return
        # Surface a terminal event so the chat window resets instead of
        # hanging in the thinking state forever waiting for a reply that
        # won't come.
        if self.chat_window is not None:
            self.chat_window.set_daemon_status("crashed")
            self.chat_window.signals.completed.emit(None)

    # --- Bundled dashboard bus -----------------------------------------
    #
    # In bundled mode the chat window calls the daemon itself, with its own
    # callbacks. The dashboard does the same through this hook. The daemon
    # answers from a worker thread, where a widget must not be touched, so
    # each event is rewritten as the ``__CHAT__:`` line the subprocess bus
    # would have carried and emitted through ``_dashboard_chat_signals``,
    # which queues it onto the main thread. The dashboard has one parser for
    # the wire format, whichever process the daemon runs in.

    def _submit_dashboard_bundled(self, text: str) -> None:
        from jarvis import daemon

        emit = self._dashboard_chat_signals.line_received.emit

        def forward(kind: str):
            # ``busy`` carries no payload, hence the default.
            return lambda data=None: emit(_chat_event_line(kind, data))

        debug_log("dashboard query submitted to the in-process daemon", "desktop")
        daemon.submit_text_query(
            text,
            on_start=forward("start"),
            on_token=forward("token"),
            on_stage=forward("stage"),
            on_complete=forward("complete"),
            on_busy=forward("busy"),
        )

    def _on_dashboard_chat_line(self, line: str) -> None:
        """Hand a bundled daemon's answer to the dashboard, on the main thread."""
        dashboard = getattr(self, "dashboard_window", None)
        if dashboard is not None:
            dashboard.process_ipc_line(line)

    def _cancel_chat_subprocess(self) -> None:
        from jarvis.daemon import CHAT_CANCEL_IPC_PREFIX

        self._write_daemon_stdin(CHAT_CANCEL_IPC_PREFIX, "cancel")

    def _control_chat_subprocess(self, kind: str, payload: Optional[dict] = None) -> None:
        if kind != "rewind":
            debug_log(f"unknown chat control command: {kind}", "desktop")
            return
        import json as _json
        from jarvis.daemon import CHAT_REWIND_IPC_PREFIX

        line = f"{CHAT_REWIND_IPC_PREFIX}{_json.dumps(payload)}"
        if self._write_daemon_stdin(line, "rewind"):
            return
        # No daemon to answer: the window must not wait for a verdict.
        if self.chat_window is not None:
            self.chat_window.set_daemon_status("crashed")

    def _send_decision_subprocess(self, request_id: str, approved: bool) -> None:
        import json as _json
        from jarvis.daemon import CHAT_DECISION_IPC_PREFIX

        payload = {"request_id": request_id, "approved": bool(approved)}
        line = f"{CHAT_DECISION_IPC_PREFIX}{_json.dumps(payload)}"
        if not self._write_daemon_stdin(line, "decision"):
            # The card then shows the decision as not transmitted and stays
            # live, rather than looking sent when nothing heard it.
            raise RuntimeError("the daemon's stdin is closed")

    def _connect_dictation_history(self, retries_left: int = 3) -> None:
        """Wire dictation engine's result callback to the history window signal.

        Called once after daemon startup so live entries appear immediately.
        Retries up to *retries_left* times (5 s apart) if the engine isn't ready.
        """
        try:
            from jarvis.daemon import get_dictation_engine
            engine = get_dictation_engine()
            if engine is None:
                if retries_left > 0:
                    QTimer.singleShot(
                        5000,
                        lambda: self._connect_dictation_history(retries_left - 1),
                    )
                else:
                    debug_log("dictation engine never became available", "desktop")
                return
            # Share the same DictationHistory instance
            engine.history = self._dictation_history
            # Route new-entry notifications through the Qt signal
            engine.set_on_dictation_result(
                lambda entry: self.dictation_history_window.signals.new_entry.emit(entry)
            )
            debug_log("dictation history connected to UI", "desktop")
        except Exception as e:
            debug_log(f"failed to connect dictation history: {e}", "desktop")

    def show_face_window(self) -> None:
        """Show the face window and bring it to front, restored if minimised."""
        if self.face_window.isMinimized():
            self.face_window.showNormal()
        self.face_window.show()
        self.face_window.raise_()
        self.face_window.activateWindow()

    def _build_floating_orb(self):
        """Construct the floating orb window wired to the shared
        JarvisState, or return ``None`` if the orb stack can't load
        (the app then runs without it). The orb's StateController polls
        ``get_jarvis_state().state`` each frame and maps it to the orb's
        visual mode, so the floating orb tracks the voice pipeline with
        no extra signal wiring."""
        try:
            from desktop_app.orb.orb_window import OrbWindow
            from desktop_app.orb.state_controller import StateController

            particles = True
            try:
                from jarvis.config import load_settings

                particles = bool(load_settings().ui.orb_particles_enabled)
            except Exception:
                pass

            controller = StateController(
                jarvis_state_provider=lambda: get_jarvis_state().state
            )
            return OrbWindow(state_controller=controller, particles_enabled=particles)
        except Exception as exc:
            debug_log(f"floating orb unavailable, continuing without it: {exc}", "desktop")
            return None

    def show_orb_window(self) -> None:
        """Show the floating orb (no-op if it failed to build)."""
        if self.orb_window is not None:
            self.orb_window.show_orb()

    def toggle_orb_window(self) -> None:
        """Toggle the floating orb's visibility from the tray menu."""
        if self.orb_window is None:
            return
        if self.orb_window.isVisible():
            self.orb_window.hide_orb()
        else:
            self.orb_window.show_orb()

    def open_directory(self, directory_path: Path, directory_name: str) -> None:
        """Open a directory in the system file manager."""
        try:
            # Ensure directory exists
            directory_path.mkdir(parents=True, exist_ok=True)

            # Open directory based on platform
            if sys.platform == "darwin":  # macOS
                subprocess.Popen(["open", str(directory_path)])
            elif sys.platform == "win32":  # Windows
                os.startfile(str(directory_path))
            else:  # Linux and other Unix-like systems
                subprocess.Popen(["xdg-open", str(directory_path)])

            debug_log(f"opened {directory_name} directory: {directory_path}", "desktop")
            self.log_signals.new_log.emit(f"📂 Opened {directory_name} directory\n")
        except Exception as e:
            debug_log(f"failed to open {directory_name} directory: {e}", "desktop")
            self.log_signals.new_log.emit(f"❌ Failed to open {directory_name} directory: {str(e)}\n")
            self.tray_icon.showMessage(
                f"Error Opening {directory_name} Directory",
                f"Failed to open directory: {str(e)}",
                QSystemTrayIcon.MessageIcon.Warning,
                3000
            )

    def open_config_directory(self) -> None:
        """Open the configuration directory in the system file manager."""
        config_path = default_config_path()
        config_dir = config_path.parent
        self.open_directory(config_dir, "Config")

    def open_data_directory(self) -> None:
        """Open the data directory (where database is stored) in the system file manager."""
        db_path = Path(_default_db_path())
        data_dir = db_path.parent
        self.open_directory(data_dir, "Data")

    def get_icon_path(self, icon_name: str) -> Path:
        """Get the path to an icon file."""
        # Try to find icons in the package directory
        package_dir = Path(__file__).parent
        icons_dir = package_dir / "desktop_assets"
        icon_path = icons_dir / icon_name

        if icon_path.exists():
            return icon_path

        # Fallback: return a simple colored icon
        return icon_path

    def update_icon(self) -> None:
        """Update the tray icon based on current state."""
        if self.is_listening:
            icon_name = "icon_listening.png"
        else:
            icon_name = "icon_idle.png"

        icon_path = self.get_icon_path(icon_name)

        # If icon file doesn't exist, use a default from system
        if icon_path.exists():
            icon = QIcon(str(icon_path))
        else:
            # Use a simple text-based icon as fallback
            from PyQt6.QtGui import QPixmap, QPainter, QColor, QFont
            pixmap = QPixmap(64, 64)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)

            # Draw a circle
            color = QColor("#4CAF50" if self.is_listening else "#9E9E9E")
            painter.setBrush(color)
            painter.setPen(color)
            painter.drawEllipse(4, 4, 56, 56)

            # Draw letter J
            painter.setPen(Qt.GlobalColor.white)
            font = QFont("Arial", 32, QFont.Weight.Bold)
            painter.setFont(font)
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "J")

            painter.end()
            icon = QIcon(pixmap)

        self.tray_icon.setIcon(icon)

    def _refresh_daemon_actions(self) -> None:
        """Bring the tray's daemon entries and status line in line with the
        daemon: listening, stopped, or a stop in progress.

        During a stop the toggle says so and, like the quick stop and the
        setup wizard, cannot be clicked: each would start or stop her
        inside the stop.
        """
        stopping = self._daemon_stopping
        if stopping:
            self.toggle_action.setText("⏳ Stopping…")
            self.status_action.setText("🟠 Status: Stopping…")
        elif self.is_listening:
            self.toggle_action.setText("⏸️ Stop Listening")
            self.status_action.setText("🟢 Status: Listening")
        else:
            self.toggle_action.setText("▶️ Start Listening")
            self.status_action.setText("⚪ Status: Stopped")
        self.toggle_action.setEnabled(not stopping)
        self.quick_stop_action.setEnabled(self.is_listening and not stopping)
        self.setup_wizard_action.setEnabled(not stopping)
        self._refresh_conversation_destination()
        self.update_icon()

    def toggle_listening(self) -> None:
        """Toggle the Jarvis daemon on/off."""
        if self.is_listening:
            self.stop_daemon()
        else:
            self.start_daemon()

    def quick_stop_daemon(self) -> None:
        """Stop the daemon quickly without the final shutdown diary pass."""
        if not self.is_listening:
            return
        debug_log("fast stop requested from tray", "desktop")
        self.stop_daemon(show_diary_dialog=False, skip_diary_update=True)

    def start_daemon(self) -> None:
        """Start the Jarvis daemon."""
        # A daemon started inside a stop is one that stop then kills
        # (subprocess) or forgets while it runs (bundled).
        if self._daemon_stopping:
            debug_log("start refused: a stop is in progress", "desktop")
            return
        self._set_chat_daemon_status("starting")
        try:
            if self.is_bundled:
                # When bundled, run daemon in a QThread since Qt components may be used

                class DaemonThread(QThread):
                    """QThread to run the daemon."""
                    def __init__(self, log_signals):
                        super().__init__()
                        self.log_signals = log_signals

                    def run(self):
                        """Run the daemon in this QThread."""
                        import sys as sys_module
                        old_stdout = sys_module.stdout
                        old_stderr = sys_module.stderr

                        try:
                            # Redirect stdout/stderr to capture logs
                            class LogWriter:
                                def __init__(self, emit_func):
                                    self.emit_func = emit_func
                                    self.buffer = ""

                                def write(self, text):
                                    if text:
                                        # Handle both bytes and str (Flask can send bytes)
                                        if isinstance(text, bytes):
                                            text = text.decode('utf-8', errors='replace')
                                        self.buffer += text
                                        if '\n' in self.buffer:
                                            lines = self.buffer.split('\n')
                                            self.buffer = lines[-1]
                                            for line in lines[:-1]:
                                                if line.strip() and _should_emit_as_log(line):
                                                    self.emit_func(line + '\n')

                                def flush(self):
                                    if self.buffer.strip():
                                        self.emit_func(self.buffer)
                                        self.buffer = ""

                            log_writer = LogWriter(self.log_signals.new_log.emit)
                            sys_module.stdout = log_writer
                            sys_module.stderr = log_writer

                            try:
                                # Import and run the daemon
                                from jarvis.daemon import main as daemon_main
                                self.log_signals.new_log.emit("🚀 Jarvis daemon started\n")
                                self.log_signals.new_log.emit("📋 Initializing daemon components...\n")

                                # Run daemon - this should run the main loop
                                daemon_main()

                                from jarvis.daemon import is_stop_requested
                                if is_stop_requested():
                                    self.log_signals.new_log.emit("✅ Daemon stopped gracefully\n")
                                else:
                                    self.log_signals.new_log.emit("⚠️ Daemon exited unexpectedly\n")
                            except KeyboardInterrupt:
                                self.log_signals.new_log.emit("⏸️ Daemon interrupted\n")
                            except Exception as e:
                                error_msg = f"❌ Daemon runtime error: {str(e)}\n{traceback.format_exc()}\n"
                                self.log_signals.new_log.emit(error_msg)
                                # Also try to log via debug_log (though it might not work)
                                try:
                                    debug_log(f"daemon thread error: {e}", "desktop")
                                except Exception:
                                    pass
                            finally:
                                sys_module.stdout = old_stdout
                                sys_module.stderr = old_stderr
                        except Exception as e:
                            # Outer exception handler for setup errors
                            error_msg = f"❌ Daemon setup error: {str(e)}\n{traceback.format_exc()}\n"
                            try:
                                self.log_signals.new_log.emit(error_msg)
                            except Exception:
                                # If we can't emit, at least try stdout
                                print(error_msg, file=old_stderr)

                # Bundled mode: the daemon runs in-process, so there is no
                # stdout bus. It calls these directly, from a worker
                # thread — hence the marshalling onto the Qt main thread.
                try:
                    from jarvis.daemon import set_confirmation_callbacks

                    set_confirmation_callbacks(
                        on_confirm=lambda action: self._confirm_signals.raised.emit(
                            _confirmation_payload(action)
                        ),
                        on_confirm_settled=lambda rid, outcome:
                            self._confirm_signals.settled.emit(rid, outcome),
                        on_confirm_reply=lambda reply:
                            self._chat_ipc_signals.line_received.emit(
                                _chat_event_line("complete", reply)
                            ),
                        on_routine_trouble=lambda nom, raison, stopped:
                            self._confirm_signals.routine_trouble.emit(
                                {"nom": nom, "raison": raison, "arretee": stopped}
                            ),
                        on_reminder_failed=lambda texte, quand, raison:
                            self._confirm_signals.reminder_failed.emit(
                                {"texte": texte, "due_local": quand, "raison": raison}
                            ),
                        on_delegation_done=lambda data:
                            self._chat_ipc_signals.line_received.emit(
                                _chat_event_line("delegation_done", data)
                            ),
                    )
                except Exception as exc:
                    debug_log(f"confirmation callbacks not wired: {exc}", "desktop")

                # The chat window calls the daemon module itself in this
                # mode, so only the dashboard needs a hook.
                self._dashboard_submit_fn = self._submit_dashboard_bundled

                self.daemon_thread = DaemonThread(self.log_signals)
                # Connect finished signal to reset UI state
                self.daemon_thread.finished.connect(lambda: self._on_daemon_finished())
                self.daemon_thread.start()

                # Connect dictation engine to history window once daemon is ready
                QTimer.singleShot(3000, self._connect_dictation_history)
            else:
                # When not bundled, use subprocess as before
                from jarvis.utils.console import CONSOLE_TOKEN_ENV

                python_exe = sys.executable
                env = _daemon_subprocess_env()
                # A secret of this launch's own: her control lines start
                # with it, and nothing else she prints can (see
                # _read_daemon_logs).
                console_token = secrets.token_hex(16)
                env[CONSOLE_TOKEN_ENV] = console_token

                # Use creationflags to prevent console window popup on Windows
                # CREATE_NEW_PROCESS_GROUP is needed for CTRL_BREAK_EVENT to work
                creationflags = 0
                if sys.platform == 'win32':
                    creationflags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP

                # Read before she starts reading the code, so a commit
                # landing as she starts costs a restart rather than one
                # missed.
                self._new_code_stop_asked = False
                self._relaunch_asked = False
                self._daemon_revision = _checkout_revision()
                if self._app_revision is None:
                    self._app_revision = self._daemon_revision

                self.daemon_process = subprocess.Popen(
                    [python_exe, "-m", "jarvis.main"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    bufsize=1,
                    env=env,
                    creationflags=creationflags,
                )

                # In subprocess mode the chat window can't call the daemon
                # directly, so its hooks write __CHAT_QUERY__: and its
                # sibling lines to stdin. Replies come back as __CHAT__:
                # events on stdout, parsed in _read_daemon_logs and routed
                # to the chat window's signals. A decision on a waiting
                # confirmation travels the same way: the one line on the bus
                # that authorises an irreversible action, validated by the
                # daemon on arrival rather than trusted from this side.
                from desktop_app.chat_window import set_decision_writer

                set_decision_writer(self._send_decision_subprocess)

                self._chat_submit_fn = self._submit_chat_subprocess
                self._chat_cancel_fn = self._cancel_chat_subprocess
                self._chat_control_fn = self._control_chat_subprocess
                self._dashboard_submit_fn = self._submit_chat_subprocess
                # A window created while no daemon ran has no hooks yet;
                # one that outlived a previous daemon had them cleared.
                if self.chat_window is not None:
                    self.chat_window.set_daemon_hooks(**self._chat_hooks())
                    self.chat_window.set_daemon_status("running")

                # Start log reader thread
                log_thread = threading.Thread(
                    target=self._read_daemon_logs,
                    args=(self.daemon_process, console_token),
                    daemon=True
                )
                log_thread.start()
                self.log_reader_threads.append(log_thread)
                self._daemon_reader = log_thread
                self.log_signals.new_log.emit("🚀 Jarvis daemon started\n")

            # She reads her settings once, as she starts: this reading is
            # named until she stops.
            self._conversation_destination_at_start = _read_conversation_destination()
            self.is_listening = True
            self._refresh_daemon_actions()
            self._set_chat_daemon_status("running")

            # The log viewer is a debug surface, available on demand via
            # the "📝 View Logs" tray action. The dashboard is the primary
            # window.

            self.tray_icon.showMessage(
                "Jarvis Started",
                "Voice assistant is now listening",
                QSystemTrayIcon.MessageIcon.Information,
                2000
            )

            # The orb (floating window and chat panel) is the assistant's
            # visual; the low-poly face is not auto-shown on start and
            # stays available on demand via the tray "👤 Show Face" action
            # for anyone who prefers it.

            debug_log("daemon started from desktop app", "desktop")

        except Exception as e:
            debug_log(f"failed to start daemon: {e}", "desktop")
            self._clear_chat_hooks()
            self._set_chat_daemon_status("crashed")
            # The settings may have changed on the way here (the setup
            # wizard saves as it goes); she is not listening.
            self._refresh_conversation_destination()
            self.log_signals.new_log.emit(f"❌ Failed to start: {str(e)}\n{traceback.format_exc()}\n")
            self.tray_icon.showMessage(
                "Error Starting Jarvis",
                f"Failed to start: {str(e)}",
                QSystemTrayIcon.MessageIcon.Critical,
                3000
            )

    def _on_daemon_finished(self) -> None:
        """Called when the daemon thread ends without a stop asking it to.

        During a stop the thread ending is what the stop waits for, and the
        stop does the rest.
        """
        if self._daemon_stopping:
            return
        if self.is_listening:
            self.is_listening = False
            self._clear_chat_hooks()
            self._refresh_daemon_actions()
            self.daemon_thread = None
            self._set_chat_daemon_status("crashed")
            # Reset face to asleep so it doesn't look ready while daemon is down
            get_jarvis_state().set_state(JarvisState.ASLEEP)

    def _read_daemon_logs(self, process, console_token: str) -> None:
        """Read logs from daemon subprocess in a background thread.

        It reads the process it was started for to its end, even once a
        new one has taken its place.

        A line is one of her control lines (a chat or diary event, her stop
        for new code) only when it starts with ``console_token``, the secret
        named for her launch, and it is followed with the secret taken off.
        Any other line is console text, which anything she runs can have
        her print (a tool's error, a page it read): never followed, whatever
        it looks like, and shown in the log viewer unless it is a chat line.
        """
        if not process or not process.stdout:
            return

        from jarvis.daemon import CHAT_IPC_PREFIX, DIARY_IPC_PREFIX, STOPPING_FOR_NEW_CODE

        try:
            while True:
                line = process.stdout.readline()
                if not line:
                    # EOF - process has ended
                    debug_log("log reader: EOF reached, daemon stdout closed", "desktop")
                    break
                hers = bool(console_token) and line.startswith(console_token)
                if console_token:
                    # Taken off before anything reads or shows the line, every
                    # time it appears: her print can share a line with another
                    # thread's text, or with another print of hers.
                    line = line.replace(console_token, "")
                if not hers:
                    if any(mark in line for mark in (CHAT_IPC_PREFIX, DIARY_IPC_PREFIX, STOPPING_FOR_NEW_CODE)):
                        debug_log("log reader: a line shaped like a control line, without her secret: not followed", "desktop")
                else:
                    # Only once she was asked: one printed before the
                    # request is not her answer to it.
                    if line.startswith(STOPPING_FOR_NEW_CODE) and self._new_code_stop_asked:
                        self._new_code_stop_said = (process, time.monotonic())
                    if line.startswith(DIARY_IPC_PREFIX):
                        self.log_signals.diary_event.emit(line)
                    # Route chat events to the main thread via the IPC signal
                    # bridge. The line is parsed and the chat window is created
                    # on the Qt main thread, never here on the log reader thread
                    # (Qt widgets must be created on the GUI thread).
                    if line.startswith(CHAT_IPC_PREFIX):
                        self._chat_ipc_signals.line_received.emit(line)
                if _should_emit_as_log(line):
                    self.log_signals.new_log.emit(line)
        except Exception as e:
            debug_log(f"log reader error: {e}", "desktop")
            self.log_signals.new_log.emit(f"⚠️ Log reader error: {e}\n")

    def _on_chat_ipc_line(self, line: str) -> None:
        """Handle a ``__CHAT__:`` event line on the Qt main thread.

        Creates the chat window lazily (safe on the GUI thread) and forwards
        the line to ``ChatWindow.process_ipc_line`` for parsing + signal emit.
        """
        if self.chat_window is None:
            self._create_chat_window()
        self.chat_window.process_ipc_line(line)
        # The tray needs the same events: it is the only surface always
        # present, and for a destructive action it is the only route to a
        # decision when every window is closed.
        self._route_confirmation_line(line)
        # Fan the same daemon event out to the dashboard if it's open, so
        # its conversation panel + orb stay in sync with the chat window.
        # getattr: the attribute is absent on builds without WebEngine (and on
        # partially-constructed trays), and a missing dashboard must never
        # break delivery of a reply to the chat window.
        dashboard = getattr(self, "dashboard_window", None)
        if dashboard is not None:
            dashboard.process_ipc_line(line)

    def stop_daemon(
        self,
        show_diary_dialog: bool = True,
        skip_diary_update: bool = False,
    ) -> None:
        """Stop the Jarvis daemon.

        One stop at a time: the wait below turns the event loop, so a click
        can ask for another stop or a start while it runs, and both are
        refused until it returns.

        Args:
            show_diary_dialog: If True (and bundled), shows a dialog with live diary update progress.
            skip_diary_update: If True, skips the final shutdown diary LLM pass.
        """
        if self._daemon_stopping:
            debug_log("stop refused: a stop is already in progress", "desktop")
            return

        diary_dialog = None

        debug_log(
            f"stop_daemon called: is_bundled={self.is_bundled}, "
            f"daemon_thread={self.daemon_thread}, "
            f"show_diary_dialog={show_diary_dialog}, "
            f"skip_diary_update={skip_diary_update}",
            "desktop",
        )

        self._daemon_stopping = True
        try:
            self._refresh_daemon_actions()
            self._set_chat_daemon_status("stopping")
            if self.is_bundled and self.daemon_thread:
                # When running in a QThread, use the stop flag for graceful shutdown
                # This ensures the daemon's finally block runs (for diary update)
                self.log_signals.new_log.emit("⏸️ Stopping Jarvis daemon...\n")

                # Show diary update dialog for bundled app
                if show_diary_dialog:
                    diary_dialog = DiaryUpdateDialog()

                    # Set up thread-safe callbacks that emit Qt signals
                    # These callbacks run in the daemon thread, so we use signals
                    def on_token(token: str):
                        diary_dialog.signals.token_received.emit(token)

                    def on_status(status: str):
                        diary_dialog.signals.status_changed.emit(status)

                    def on_chunks(chunks: list):
                        # Use signal for thread-safe cross-thread communication
                        diary_dialog.signals.chunks_received.emit(chunks)

                    def on_complete(success: bool):
                        diary_dialog.signals.completed.emit(success)

                    # Set callbacks in daemon before requesting stop
                    from jarvis.daemon import set_diary_update_callbacks, request_stop
                    set_diary_update_callbacks(
                        on_token=on_token,
                        on_status=on_status,
                        on_chunks=on_chunks,
                        on_complete=on_complete,
                    )

                    # Hide other windows while showing diary dialog
                    if hasattr(self, 'face_window') and self.face_window and self.face_window.isVisible():
                        self.face_window.hide()
                    if hasattr(self, 'log_viewer') and self.log_viewer.isVisible():
                        self.log_viewer.hide()

                    # Show dialog (non-modal so we can process events)
                    diary_dialog.show()
                    diary_dialog.raise_()
                    diary_dialog.activateWindow()
                    self.app.processEvents()

                    # Request graceful stop
                    request_stop(skip_diary_update=skip_diary_update)

                    # Process events while waiting for thread to finish
                    # Note: We avoid QThread.terminate() as it can corrupt state
                    # If the daemon doesn't stop gracefully, it will be killed on process exit
                    start_time = time.time()
                    warned = False
                    while not self.daemon_thread.isFinished():
                        self.app.processEvents()
                        elapsed = time.time() - start_time
                        if elapsed > DAEMON_SHUTDOWN_WAIT_SECONDS and not warned:
                            self.log_signals.new_log.emit("⚠️ Daemon taking longer than expected...\n")
                            debug_log("daemon thread not responding to stop request", "desktop")
                            warned = True
                        # Keep waiting up to 3x the timeout before giving up
                        if elapsed > DAEMON_SHUTDOWN_WAIT_SECONDS * 3:
                            self.log_signals.new_log.emit("⚠️ Giving up waiting for daemon\n")
                            break
                        time.sleep(0.05)

                    # Brief delay to show completion state
                    self.app.processEvents()
                    time.sleep(0.5)

                    # Close dialog
                    diary_dialog.close()

                    # Clear callbacks
                    set_diary_update_callbacks()
                else:
                    # No dialog - simple wait
                    # Note: We avoid QThread.terminate() as it can corrupt state
                    from jarvis.daemon import request_stop
                    request_stop(skip_diary_update=skip_diary_update)

                    if not self.daemon_thread.wait(DAEMON_SHUTDOWN_WAIT_SECONDS * 1000):
                        self.log_signals.new_log.emit("⚠️ Daemon taking longer than expected...\n")
                        debug_log("daemon thread not responding to stop request", "desktop")
                        # Wait up to 3x timeout total before giving up
                        self.daemon_thread.wait(DAEMON_SHUTDOWN_WAIT_SECONDS * 2000)

                self.daemon_thread = None
                self._clear_chat_hooks()
            elif self.daemon_process:
                # For subprocess mode, show diary dialog with IPC-based updates
                # The existing log reader thread emits her diary events, read
                # after her launch's secret; we use a queue to collect them
                # and process them in the main loop to avoid cross-thread Qt
                # signal issues
                import queue

                diary_events = queue.Queue()
                ipc_received = False

                # Connect to her diary events and put them into queue for main loop processing
                def queue_diary_event(line: str):
                    diary_events.put(line)

                self.log_signals.diary_event.connect(queue_diary_event)

                if show_diary_dialog:
                    diary_dialog = DiaryUpdateDialog()
                    diary_dialog.set_status("Shutting down...")
                    diary_dialog.show()
                    diary_dialog.raise_()
                    diary_dialog.activateWindow()
                    self.app.processEvents()

                    # Hide other windows
                    if hasattr(self, 'face_window') and self.face_window and self.face_window.isVisible():
                        self.face_window.hide()
                    if hasattr(self, 'log_viewer') and self.log_viewer.isVisible():
                        self.log_viewer.hide()

                # Send signal for graceful shutdown. Fast stop goes through
                # stdin so the subprocess receives the skip-diary flag before
                # entering its shutdown block.
                if skip_diary_update:
                    try:
                        from jarvis.daemon import SHUTDOWN_SKIP_DIARY_COMMAND
                        if self.daemon_process.stdin:
                            self.daemon_process.stdin.write(
                                f"{SHUTDOWN_SKIP_DIARY_COMMAND}\n"
                            )
                            self.daemon_process.stdin.flush()
                    except Exception as exc:
                        debug_log(f"fast stop stdin command failed: {exc}", "desktop")
                        self.daemon_process.send_signal(signal.SIGINT)
                elif sys.platform == "win32":
                    # On Windows, signals don't work reliably with CREATE_NO_WINDOW
                    # Close stdin to trigger graceful shutdown in daemon
                    try:
                        if self.daemon_process.stdin:
                            self.daemon_process.stdin.close()
                    except Exception:
                        pass
                    # Also try signal as backup
                    try:
                        self.daemon_process.send_signal(signal.CTRL_BREAK_EVENT)
                    except Exception:
                        pass
                else:
                    self.daemon_process.send_signal(signal.SIGINT)

                # Wait for process to terminate while processing queued log lines
                start_time = time.time()
                last_status_update = 0

                while True:
                    # Process Qt events to receive signals from log reader thread
                    self.app.processEvents()
                    elapsed = time.time() - start_time

                    # Hand the diary dialog her diary events read so far
                    while True:
                        try:
                            line = diary_events.get_nowait()
                            if diary_dialog:
                                debug_log(f"IPC event found: {line[:80]}", "desktop")
                                if diary_dialog.process_log_line(line):
                                    ipc_received = True
                        except queue.Empty:
                            break

                    # Check if process has exited
                    if self.daemon_process.poll() is not None:
                        # Process exited - drain remaining queue items
                        self.app.processEvents()
                        time.sleep(0.1)  # Brief wait for any final signals
                        self.app.processEvents()
                        while True:
                            try:
                                line = diary_events.get_nowait()
                                if diary_dialog and diary_dialog.process_log_line(line):
                                    ipc_received = True
                            except queue.Empty:
                                break
                        break

                    # Update status periodically if no IPC events received
                    if diary_dialog and not ipc_received and int(elapsed) > last_status_update:
                        last_status_update = int(elapsed)
                        if elapsed < 10:
                            diary_dialog.set_status("Saving diary...")
                        elif elapsed < 30:
                            diary_dialog.set_status("Still saving... (AI is thinking)")
                        else:
                            diary_dialog.set_status(f"Taking longer than expected ({int(elapsed)}s)...")

                    # Check timeout
                    if elapsed > DAEMON_SHUTDOWN_WAIT_SECONDS:
                        debug_log("subprocess shutdown timeout - killing process", "desktop")
                        self.daemon_process.kill()
                        self.daemon_process.wait()
                        break

                    time.sleep(0.02)

                # Disconnect queue handler
                try:
                    self.log_signals.diary_event.disconnect(queue_diary_event)
                except Exception:
                    pass

                # Close diary dialog
                if diary_dialog:
                    # If no IPC events received (older daemon?), mark complete manually
                    if not ipc_received:
                        diary_dialog.mark_completed(True)
                    self.app.processEvents()
                    time.sleep(0.5)
                    diary_dialog.close()

                self.daemon_process = None
                self._clear_chat_hooks()

            self.is_listening = False
            self._set_chat_daemon_status("stopped")
            # Reset face to asleep so it doesn't look ready while daemon is down
            get_jarvis_state().set_state(JarvisState.ASLEEP)

            self.tray_icon.showMessage(
                "Jarvis Stopped",
                "Voice assistant is no longer listening",
                QSystemTrayIcon.MessageIcon.Information,
                2000
            )

            self.log_signals.new_log.emit("⏸️ Jarvis daemon stopped\n")
            debug_log("daemon stopped from desktop app", "desktop")

        except Exception as e:
            debug_log(f"failed to stop daemon: {e}", "desktop")
            self.log_signals.new_log.emit(f"❌ Failed to stop: {str(e)}\n")
        finally:
            self._daemon_stopping = False
            self._refresh_daemon_actions()
            # Ensure dialog is closed
            if diary_dialog:
                diary_dialog.close()

    def _check_for_new_code(self) -> None:
        """Ask the daemon to stop for new code once nothing is in hand, when
        the checkout's commit has moved since she started. Once per daemon:
        the next one reads the commit afresh."""
        if (self.is_bundled or self._daemon_stopping or self._new_code_stop_asked
                or self._relaunch_asked
                or self.daemon_process is None or self._daemon_revision is None):
            return
        if not _restart_on_new_code_enabled():
            return
        revision = _checkout_revision()
        if revision is None or revision == self._daemon_revision:
            return
        # Mid-rebase or mid-merge the tree may not run: wait for the end.
        if _git_operation_in_progress():
            debug_log("🔄 new code seen, waiting: a git operation is under way", "desktop")
            return
        if _changed(self._daemon_revision, revision, *_DEPENDENCY_FILES):
            self._ask_for_relaunch(
                "🔄 New code needs new dependencies: relaunch the app to run it\n",
                "Its requirements changed, and a restart installs nothing: "
                "relaunch the app to run the new code",
            )
            debug_log(f"🔄 new code {revision[:8]} changes the requirements: relaunch asked", "desktop")
            return
        if not _reads_console_token(revision):
            self._ask_for_relaunch(
                "🔄 New code does not read this app's console secret: relaunch the app to run it\n",
                "Its Jarvis does not read this app's console secret, so this app "
                "could not follow her: relaunch the app to run the new code",
            )
            debug_log(f"🔄 new code {revision[:8]} does not read the console secret: relaunch asked", "desktop")
            return
        from jarvis.daemon import STOP_WHEN_IDLE_COMMAND

        try:
            self.daemon_process.stdin.write(f"{STOP_WHEN_IDLE_COMMAND}\n")
            self.daemon_process.stdin.flush()
        except Exception as exc:
            debug_log(f"stop-when-idle request not sent: {exc}", "desktop")
            return
        self._new_code_stop_asked = True
        self.log_signals.new_log.emit(
            "🔄 New code in the checkout: Jarvis restarts once she is idle\n"
        )
        debug_log(
            f"🔄 new code {revision[:8]} (daemon on {self._daemon_revision[:8]}): "
            "asked her to stop once idle",
            "desktop",
        )

    def _ask_for_relaunch(self, log_line: str, notice: str) -> None:
        """New code a restart cannot run: say so once for this daemon, in
        the log viewer and a notification, and let her keep the code she
        has."""
        self._relaunch_asked = True
        self.log_signals.new_log.emit(log_line)
        self.tray_icon.showMessage(
            "New Code Needs a Relaunch",
            notice,
            QSystemTrayIcon.MessageIcon.Information,
            6000,
        )

    def _stopped_for_new_code(self, ended) -> bool:
        """Whether the daemon that ended was asked to stop for new code and
        said it was doing so. Its exit code is not read: a process can fail
        while tearing down after it said so, and she is still owed a start."""
        if not self._new_code_stop_asked:
            return False
        # Its stdout has ended with it; let its reader finish what was left.
        reader = self._daemon_reader
        if self._said_stopping_for_new_code() is not ended and reader is not None:
            reader.join(timeout=2.0)
        return self._said_stopping_for_new_code() is ended

    def _said_stopping_for_new_code(self):
        """The daemon process that said it is stopping for new code, if any."""
        said = self._new_code_stop_said
        return said[0] if said else None

    def _end_overdue_new_code_stop(self) -> None:
        """Kill the daemon when she said she is stopping for new code and
        still runs NEW_CODE_STOP_WAIT_SECONDS later. A teardown that hangs
        would otherwise leave her deaf, with no word of it, at a moment
        chosen because no one was there. Once her process has ended she is
        started again as if she had ended herself. Tried once per daemon."""
        process = self.daemon_process
        said = self._new_code_stop_said
        if (process is None or said is None or said[0] is not process
                or self._new_code_stop_killed is process
                or process.poll() is not None):
            return
        if time.monotonic() - said[1] < NEW_CODE_STOP_WAIT_SECONDS:
            return
        self._new_code_stop_killed = process
        self.log_signals.new_log.emit(
            f"⚠️ Jarvis did not end within {NEW_CODE_STOP_WAIT_SECONDS} s of "
            "stopping for the new code: ending her\n"
        )
        debug_log("🔄 daemon still running past its stop for new code: killing it", "desktop")
        try:
            process.kill()
            process.wait(timeout=1)
            return
        except Exception as exc:
            debug_log(f"🔄 the daemon did not end when killed: {exc}", "desktop")
        # Still there: she stays deaf until her process goes, and is
        # started again then.
        self.log_signals.new_log.emit("⚠️ Jarvis could not be ended: she is not listening\n")
        self.tray_icon.showMessage(
            "Jarvis Is Not Responding",
            "She did not stop for the new code and could not be ended",
            QSystemTrayIcon.MessageIcon.Warning,
            6000,
        )

    def _start_again_on_new_code(self) -> None:
        """Start the daemon again after she stopped herself for new code."""
        self.is_listening = False
        self.log_signals.new_log.emit("🔄 Starting Jarvis again on the new code\n")
        self.start_daemon()
        if not self.is_listening:
            # start_daemon reported why; the tray shows her stopped.
            self._refresh_daemon_actions()
            get_jarvis_state().set_state(JarvisState.ASLEEP)
            return
        message = "Voice assistant restarted on the new code"
        if (self._app_revision and self._daemon_revision
                and _desktop_app_changed(self._app_revision, self._daemon_revision)):
            message += ". The app itself changed too: relaunch it to apply those changes"
        self.tray_icon.showMessage(
            "Jarvis Restarted",
            message,
            QSystemTrayIcon.MessageIcon.Information,
            4000,
        )
        debug_log("🔄 daemon restarted on new code", "desktop")

    def check_daemon_status(self) -> None:
        """Check if the daemon process/thread is still running. In
        subprocess mode it first kills a daemon overdue on her stop for new
        code (`_end_overdue_new_code_stop`), so the same check can start her
        again."""
        # A daemon that ends during a stop is the stop's to report.
        if self._daemon_stopping:
            return
        if self.is_bundled and self.daemon_thread:
            # Check if QThread is still running
            if self.daemon_thread.isFinished() and self.is_listening:
                # Thread has terminated
                self._on_daemon_finished()
                self.tray_icon.showMessage(
                    "Jarvis Stopped",
                    "Voice assistant process ended unexpectedly",
                    QSystemTrayIcon.MessageIcon.Warning,
                    3000
                )
                debug_log("daemon thread ended unexpectedly", "desktop")
        elif self.daemon_process:
            self._end_overdue_new_code_stop()
            # Check if process is still alive
            poll = self.daemon_process.poll()
            if poll is not None:
                # Process has terminated
                ended, self.daemon_process = self.daemon_process, None
                self._clear_chat_hooks()
                if self.is_listening and self._stopped_for_new_code(ended):
                    self._start_again_on_new_code()
                    return
                if self.is_listening:
                    self.is_listening = False
                    self._refresh_daemon_actions()
                    self._set_chat_daemon_status("crashed")

                    self.tray_icon.showMessage(
                        "Jarvis Stopped",
                        "Voice assistant process ended unexpectedly",
                        QSystemTrayIcon.MessageIcon.Warning,
                        3000
                    )

                    debug_log("daemon process ended unexpectedly", "desktop")

    def quit_app(self, skip_diary: bool = False) -> None:
        """Quit the desktop app.

        Args:
            skip_diary: If True, skips the diary dialog during shutdown.
                       Used when quitting for an update to allow faster exit.
        """
        # Stop daemon if running
        if self.is_listening:
            self.stop_daemon(show_diary_dialog=not skip_diary)

        debug_log("desktop app shutting down", "desktop")
        self.tray_icon.hide()
        self.app.quit()

    def run(self) -> int:
        """Run the application event loop."""
        return self.app.exec()


def _ollama_runtime_flags(cfg) -> tuple[bool, bool]:
    """Decide how much of the Ollama startup flow applies given the active
    providers.

    Returns ``(ollama_needed, chat_on_ollama)``:
    - ``ollama_needed`` — the local Ollama server must be up because chat
      and/or embeddings run on it. False only for a pure OpenAI-compatible
      setup (both chat and embeddings remote), where there is nothing local
      to start or verify.
    - ``chat_on_ollama`` — the chat model is an Ollama model, so the
      chat-model verification / unsupported-model checks apply. False when
      chat runs on a remote provider (its model name is not in the Ollama
      catalogue and would be wrongly flagged as unsupported).

    Anthropic serves no embeddings, so a chat provider of ``anthropic``
    still needs the server for them.
    """
    llm_provider = getattr(cfg, "llm_provider", "ollama") or "ollama"
    embed_provider = getattr(cfg, "embedding_provider", "") or llm_provider
    ollama_needed = not (
        llm_provider == "openai_compatible" and embed_provider == "openai_compatible"
    )
    chat_on_ollama = llm_provider == "ollama"
    return ollama_needed, chat_on_ollama


def _check_openai_compat_reachable(cfg, timeout_sec: float = 4.0) -> bool:
    """True when the configured OpenAI-compatible server answers its model
    listing. Used at startup to warn the user early if their local server
    isn't running, since (unlike Ollama) Jarvis cannot start it for them."""
    try:
        from jarvis.llm import get_llm_backend
        return bool(get_llm_backend(cfg).list_models(timeout_sec=timeout_sec))
    except Exception:
        return False


def _build_unreachable_message(cfg) -> str:
    """Build the message text for the unreachable server dialog,
    without Qt dependencies so tests can verify it directly."""
    raw_base = (getattr(cfg, "llm_base_url", "") or "").strip()
    if raw_base:
        from urllib.parse import urlsplit, urlunsplit
        try:
            parts = urlsplit(raw_base)
            if parts.username or parts.password:
                host_port = parts.hostname or ""
                if parts.port:
                    host_port = f"{host_port}:{parts.port}"
                base = urlunsplit((parts.scheme, host_port, parts.path, parts.query, parts.fragment))
            else:
                base = raw_base
        except Exception:
            base = raw_base
    else:
        base = "your configured server"
    return (
        f"⚠️ Jarvis couldn't reach a ready LLM server at {base}.\n\n"
        "Make sure your local server (for example LM Studio, Ollama, llama.cpp, "
        "vLLM) is running with a model loaded, and Jarvis will connect "
        "automatically.\n\n"
        "You can open the Setup Wizard to change your server, or close and "
        "adjust Settings later via the tray menu → LLM Provider."
    )


def _show_openai_unreachable_dialog(cfg, splash: QWidget) -> bool:
    """Suspend the startup splash while the warning or setup wizard is open.
    Returns True if the setup wizard was opened and completed."""
    from PyQt6.QtWidgets import QMessageBox

    dialog = QMessageBox()
    dialog.setWindowTitle("Jarvis")
    dialog.setText(_build_unreachable_message(cfg))
    dialog.setIcon(QMessageBox.Icon.Warning)
    open_wizard_btn = dialog.addButton("🔧 Open Setup Wizard", QMessageBox.ButtonRole.ActionRole)
    dialog.addButton("Close", QMessageBox.ButtonRole.RejectRole)
    splash_was_visible = splash.isVisible()
    splash.hide()
    QApplication.processEvents()
    debug_log("startup splash hidden for server recovery dialog", "startup")
    try:
        dialog.exec()
        if dialog.clickedButton() == open_wizard_btn:
            return _run_setup_wizard()
        return False
    finally:
        splash.setVisible(splash_was_visible)


def _run_setup_wizard() -> bool:
    """Create and show the SetupWizard modally. Returns True if accepted."""
    try:
        from desktop_app.setup_wizard import SetupWizard
        wizard = SetupWizard()
        wizard.show()
        wizard.raise_()
        wizard.activateWindow()
        return wizard.exec() == wizard.DialogCode.Accepted
    except Exception as e:
        print(f"  ❌ Failed to create setup wizard: {e}", flush=True)
        return False


def main() -> int:
    """Main entry point for the desktop app."""
    from jarvis.utils.console import force_utf8_console

    force_utf8_console()

    # Required for PyInstaller: must be called before any multiprocessing
    # Without this, bundled apps can spawn infinite copies of themselves
    import multiprocessing
    multiprocessing.freeze_support()

    # Single-instance check
    # This prevents multiple tray icons and log windows from spawning
    if not acquire_single_instance_lock():
        print("⚠️ Another instance of Jarvis Desktop is already running.", flush=True)

        # Create a minimal QApplication for the dialog
        from PyQt6.QtWidgets import QApplication
        temp_app = QApplication(sys.argv)

        if show_instance_conflict_dialog():
            # User wants to kill the existing instance
            existing_pid = get_existing_instance_pid()
            if existing_pid:
                print(f"🔄 Closing existing instance (PID {existing_pid})...", flush=True)
                if kill_existing_instance(existing_pid):
                    # Wait a moment for the lock file to be released
                    import time
                    time.sleep(0.5)

                    # Try to acquire the lock again
                    if acquire_single_instance_lock():
                        print("✅ Lock acquired, starting new instance...", flush=True)
                        # Clean up temp app - we'll create the real one below
                        temp_app.quit()
                        del temp_app
                    else:
                        print("❌ Failed to acquire lock after killing existing instance.", flush=True)
                        return 1
                else:
                    print("❌ Failed to close existing instance.", flush=True)
                    return 1
            else:
                print("❌ Could not find existing instance PID.", flush=True)
                return 1
        else:
            # User chose to exit
            print("👋 Exiting.", flush=True)
            return 0

    # Check for previous crash BEFORE setting up new crash logging
    # This way we can read the old crash log before it's overwritten
    previous_crash = check_previous_crash()

    # Set up crash logging for bundled apps
    crash_log_file = setup_crash_logging()

    # Mark that this session has started (for crash detection on next launch)
    mark_session_started()

    # Register clean exit handler
    atexit.register(mark_session_clean_exit)

    print("Starting Jarvis Desktop App...", flush=True)
    print(f"Python executable: {sys.executable}", flush=True)
    print(f"Working directory: {os.getcwd()}", flush=True)
    print(f"__file__: {__file__}", flush=True)
    print(flush=True)

    # Set up signal handlers for clean shutdown
    import signal
    tray_instance = None

    def signal_handler(signum, frame):
        """Handle termination signals."""
        print(f"Received signal {signum}, shutting down...", flush=True)
        if tray_instance:
            tray_instance.cleanup_on_exit()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        print("Creating QApplication...", flush=True)
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtCore import QTimer
        print("QApplication imported successfully", flush=True)

        # Create QApplication first (needed for wizard and splash)
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)

        # Show crash report dialog if previous session crashed
        if previous_crash:
            print("⚠️ Previous session crashed, showing crash report dialog...", flush=True)
            show_crash_report_dialog(previous_crash)

        # Show splash screen during startup
        from desktop_app.splash_screen import SplashScreen
        splash = SplashScreen()
        splash.show()
        splash.set_status("Initializing...")
        app.processEvents()

        # Check if setup wizard is needed
        splash.set_status("Checking setup status...")
        print("Checking Ollama setup status...", flush=True)
        print("  Loading setup wizard module...", flush=True)
        try:
            from desktop_app.setup_wizard import (
                should_show_setup_wizard, SetupWizard,
                check_ollama_server, check_ollama_cli,
                get_required_models, check_installed_models,
                resolve_ollama_path,
            )
            print("  Setup wizard module loaded successfully", flush=True)
        except Exception as e:
            print(f"  ❌ Failed to load setup wizard: {e}", flush=True)
            traceback.print_exc()
            raise

        # Run setup check in background thread to keep splash animation alive
        from PyQt6.QtCore import QThread, pyqtSignal, QEventLoop

        class SetupCheckWorker(QThread):
            """Worker thread to check setup status without blocking UI."""
            finished = pyqtSignal(bool)  # Emits True if setup wizard needed

            def run(self):
                try:
                    result = should_show_setup_wizard()
                    self.finished.emit(result)
                except Exception as e:
                    print(f"  ❌ Setup check failed: {e}", flush=True)
                    # On error, show wizard to let user fix issues
                    self.finished.emit(True)

        setup_check_result = [None]  # Use list to allow modification in closure

        def on_setup_check_done(needs_wizard: bool):
            setup_check_result[0] = needs_wizard

        worker = SetupCheckWorker()
        worker.finished.connect(on_setup_check_done)
        worker.start()

        # Use QEventLoop to wait while keeping UI fully responsive
        # This allows the splash animation to run smoothly
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        loop.exec()

        if setup_check_result[0]:
            # Hide splash while wizard is shown
            splash.hide()
            print("🔧 Setup required - launching setup wizard...", flush=True)
            if not _run_setup_wizard():
                print("Setup wizard cancelled - exiting", flush=True)
                return 0

            print("✅ Setup wizard completed successfully", flush=True)
            # Show splash again after wizard
            splash.show()
            splash.set_status("Setup complete!")
            app.processEvents()
        else:
            print("✅ Ollama setup looks good", flush=True)

        # Local-runtime readiness. A pure OpenAI-compatible setup needs no
        # local Ollama server to start or models to pull, so skip the whole
        # block. When chat runs on Ollama we verify the chat model; when only
        # embeddings run on Ollama we just make sure the server is up.
        try:
            from jarvis.config import load_settings as _load_provider_settings
            _provider_cfg = _load_provider_settings()
            _ollama_needed, _chat_on_ollama = _ollama_runtime_flags(
                _provider_cfg
            )
        except Exception:
            _provider_cfg = None
            _ollama_needed, _chat_on_ollama = True, True

        if not _ollama_needed:
            print("🔌 OpenAI-compatible provider configured: skipping Ollama startup checks", flush=True)

            # We can't start a third-party server the way we start Ollama, so
            # check it is reachable and warn early if it isn't — otherwise the
            # user only finds out when their first request silently fails.
            splash.set_status("Checking your LLM server...")
            app.processEvents()

            class _LLMReachWorker(QThread):
                finished = pyqtSignal(bool)

                def run(self):
                    self.finished.emit(_check_openai_compat_reachable(_provider_cfg))

            _reach = [True]
            _reach_worker = _LLMReachWorker()
            _reach_worker.finished.connect(lambda ok: _reach.__setitem__(0, ok))
            _reach_loop = QEventLoop()
            _reach_worker.finished.connect(_reach_loop.quit)
            _reach_worker.start()
            _reach_loop.exec()

            if not _reach[0]:
                print("⚠️ LLM server not reachable at startup", flush=True)
                if _show_openai_unreachable_dialog(_provider_cfg, splash):
                    _provider_cfg = _load_provider_settings()
                    _ollama_needed, _chat_on_ollama = _ollama_runtime_flags(_provider_cfg)

        ollama_runtime_ownership = OllamaRuntimeOwnership()

        if _ollama_needed:
            # Even if setup was completed before, verify Ollama server is actually running
            # This handles the case where user reinstalls or Ollama service isn't auto-started
            splash.set_status("Checking Ollama server...")
            app.processEvents()

            # Run server check in background thread to keep splash animation alive
            class ServerCheckWorker(QThread):
                """Worker thread to check Ollama server status without blocking UI."""
                finished = pyqtSignal(bool, object)  # Emits (is_running, version)

                def run(self):
                    try:
                        running, ver = check_ollama_server()
                        self.finished.emit(running, ver)
                    except Exception as e:
                        print(f"  ❌ Server check failed: {e}", flush=True)
                        self.finished.emit(False, None)

            server_check_result = [None, None]  # [is_running, version]

            def on_server_check_done(running: bool, ver):
                server_check_result[0] = running
                server_check_result[1] = ver

            server_worker = ServerCheckWorker()
            server_worker.finished.connect(on_server_check_done)
            server_worker.start()

            # Use QEventLoop to wait while keeping UI fully responsive
            server_loop = QEventLoop()
            server_worker.finished.connect(server_loop.quit)
            server_loop.exec()

            is_running, version = server_check_result

            if not is_running:
                print("⚠️ Ollama server not running, attempting to start...", flush=True)
                splash.set_status("Starting Ollama server...")
                app.processEvents()

                # Get ollama path
                cli_installed, ollama_path = check_ollama_cli()
                if not cli_installed:
                    ollama_path = "ollama"
                    print(f"  ⚠️ Ollama CLI not found in standard paths, trying '{ollama_path}' from PATH", flush=True)
                else:
                    print(f"  📍 Found Ollama at: {ollama_path}", flush=True)

                # Try to start Ollama server
                ollama_process = None
                ollama_launch_method = ""
                try:
                    if sys.platform == "darwin":
                        # On macOS, try to open the Ollama app first
                        try:
                            print("  🍎 Trying to open Ollama.app...", flush=True)
                            ollama_process = subprocess.Popen(
                                ["open", "-a", "Ollama"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL
                            )
                            ollama_launch_method = "macos_app"
                        except Exception as e:
                            # Fall back to running serve command
                            print(f"  ⚠️ Ollama.app not found ({e}), trying serve command...", flush=True)
                            ollama_process = subprocess.Popen(
                                [ollama_path, "serve"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                start_new_session=True
                            )
                            ollama_launch_method = "serve"
                    elif sys.platform == "win32":
                        # On Windows, hide the console window
                        print(f"  🪟 Starting Ollama server: {ollama_path} serve", flush=True)
                        ollama_process = subprocess.Popen(
                            [ollama_path, "serve"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                        ollama_launch_method = "serve"
                    else:
                        # On Linux and other platforms
                        print(f"  🐧 Starting Ollama server: {ollama_path} serve", flush=True)
                        ollama_process = subprocess.Popen(
                            [ollama_path, "serve"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            start_new_session=True
                        )
                        ollama_launch_method = "serve"

                    ollama_runtime_ownership = OllamaRuntimeOwnership(
                        started_by_jarvis=True,
                        launch_method=ollama_launch_method,
                        process=ollama_process,
                    )
                    debug_log(
                        f"Ollama runtime launched by desktop app via {ollama_launch_method}",
                        "desktop",
                    )

                    # Verify the process started
                    if (
                        ollama_process
                        and ollama_launch_method != "macos_app"
                        and ollama_process.poll() is not None
                    ):
                        print(f"  ❌ Ollama process exited immediately with code {ollama_process.returncode}", flush=True)
                    elif ollama_launch_method == "macos_app":
                        print("  ✅ Ollama.app launch requested", flush=True)
                    else:
                        print(f"  ✅ Ollama process started (PID: {ollama_process.pid if ollama_process else 'unknown'})", flush=True)

                    # Wait for Ollama to start (up to 15 seconds)
                    splash.set_status("Waiting for Ollama to start...")
                    app.processEvents()

                    import time
                    max_wait = 15
                    wait_interval = 0.5
                    waited = 0
                    while waited < max_wait:
                        # Use shorter sleeps with more frequent UI updates for smooth animation
                        for _ in range(5):  # 5 x 100ms = 500ms total
                            time.sleep(0.1)
                            app.processEvents()
                        waited += wait_interval

                        is_running, version = check_ollama_server()
                        if is_running:
                            print(f"✅ Ollama server started (version {version})", flush=True)
                            break

                        # Update splash with progress
                        splash.set_status(f"Waiting for Ollama to start... ({int(waited)}s)")
                        app.processEvents()

                    if not is_running:
                        print("⚠️ Ollama server failed to start within timeout", flush=True)
                        # Don't block startup - daemon will handle connection errors
                except Exception as e:
                    print(f"⚠️ Failed to start Ollama: {e}", flush=True)
                    # Continue anyway - user may start Ollama manually
            else:
                print(f"✅ Ollama server is running (version {version})", flush=True)

        if _ollama_needed:
            # Verify the required Ollama models are present. get_required_models()
            # is provider-aware: it lists only models that actually run on Ollama
            # (chat + judge when chat is local; the embed model when embeddings
            # are local), so this covers the chat-on-Ollama path and the advanced
            # "remote chat + local embeddings" split alike.
            splash.set_status("Verifying required models...")
            app.processEvents()

            required_models = get_required_models()
            installed_models = check_installed_models(resolve_ollama_path())

            # Normalize model names for comparison (remove :latest suffix)
            def normalize_model(name: str) -> str:
                return name.split(":")[0] if ":" in name and name.endswith(":latest") else name

            installed_normalized = {normalize_model(m) for m in installed_models}
            missing_models = [
                m for m in required_models
                if normalize_model(m) not in installed_normalized and m not in installed_models
            ]

            if missing_models and _chat_on_ollama:
                # Chat runs on Ollama: the setup wizard lets the user pick and
                # install the chat model along with the embed + judge models.
                splash.hide()
                app.processEvents()
                print(f"⚠️ Missing required models: {missing_models}", flush=True)
                print("🔧 Opening setup wizard to install missing models...", flush=True)
                if not _run_setup_wizard():
                    print("Setup wizard cancelled - exiting", flush=True)
                    return 0

                print("✅ Model installation complete", flush=True)
                splash.show()
                splash.set_status("Models installed!")
                app.processEvents()
            elif missing_models:
                # Chat is remote, so the chat-model wizard does not apply.
                # What runs on Ollama is the embedding model and any small
                # role kept on a local tag; surface a clear, non-blocking
                # instruction rather than silently degrading — memory search
                # falls back to keyword matching and the small roles to their
                # fallbacks until the models are pulled.
                pull_cmd = "; ".join(f"ollama pull {m}" for m in missing_models)
                print(f"⚠️ Ollama model(s) not installed: {', '.join(missing_models)}", flush=True)
                print("   🧭 memory search and the small local roles fall back until you run:", flush=True)
                print(f"   💻 {pull_cmd}", flush=True)
            else:
                print("✅ All required models are installed", flush=True)

        if _chat_on_ollama:
            # Check if the user is on an unsupported chat model. Only meaningful
            # on the Ollama path — an OpenAI-compatible model name is not in the
            # Ollama catalogue and must not be flagged here.
            splash.set_status("Checking model compatibility...")
            unsupported_model = check_model_support()
            if unsupported_model:
                splash.hide()
                print(f"⚠️ Unsupported model detected: {unsupported_model}", flush=True)
                if show_unsupported_model_dialog(unsupported_model):
                    # User wants to open setup wizard
                    print("🔧 Opening setup wizard to change model...", flush=True)
                    if not _run_setup_wizard():
                        print("Setup wizard cancelled - exiting", flush=True)
                        return 0
                splash.show()
                splash.set_status("Model check complete!")
                app.processEvents()

        splash.set_status("Loading Yuba...")
        print("Initializing JarvisSystemTray...", flush=True)
        tray_instance = JarvisSystemTray(
            ollama_runtime_ownership=ollama_runtime_ownership,
        )
        print("JarvisSystemTray initialized successfully", flush=True)

        # Always auto-start listening (logs will be shown via start_daemon)
        splash.set_status("Starting voice assistant...")
        print("🚀 Auto-starting Jarvis listener...", flush=True)
        tray_instance.start_daemon()

        # Close splash screen
        splash.close_splash()

        if crash_log_file:
            # Show notification with log file location
            from PyQt6.QtWidgets import QSystemTrayIcon
            tray_instance.tray_icon.showMessage(
                "Jarvis Started",
                f"Crash logs available at:\n{crash_log_file}",
                QSystemTrayIcon.MessageIcon.Information,
                3000
            )

        print("Starting event loop...", flush=True)
        return tray_instance.run()
    except Exception as e:
        error_msg = f"desktop app fatal error: {e}\n{traceback.format_exc()}"
        print(error_msg, flush=True)
        debug_log(error_msg, "desktop")

        # Try to show an error dialog if possible
        try:
            from PyQt6.QtWidgets import QApplication, QMessageBox
            if not QApplication.instance():
                app = QApplication(sys.argv)

            msg = QMessageBox()
            msg.setIcon(QMessageBox.Icon.Critical)
            msg.setWindowTitle("Jarvis Desktop App Error")
            msg.setText("Failed to start Jarvis Desktop App")
            msg.setDetailedText(str(e) + "\n\n" + traceback.format_exc())
            if crash_log_file:
                msg.setInformativeText(f"Check log file at:\n{crash_log_file}")
            msg.exec()
        except Exception:
            # Can't show dialog, error is already logged
            pass

        return 1


if __name__ == "__main__":
    # Required for PyInstaller to handle multiprocessing correctly
    # Without this, bundled apps spawn infinite copies of themselves
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
