"""
🧹 A child process and everything it starts, ended together.

A program run for a tool can start others: `cmd.exe` runs Claude Code,
the `git` launcher on Windows runs the real git, which runs a filter.
Killing the top process alone leaves those holding its output open. On
Windows a job object holds every descendant started after it is made;
elsewhere the child runs in a session of its own and its group is
killed.
"""

from __future__ import annotations

import os
import signal
import subprocess

from ..debug import debug_log


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill the process and everything it started, walking down from it.

    Killing only the top process is not enough: on Windows an npm install
    runs `cmd.exe`, which leaves the agent itself running, and `git` on
    PATH is often a launcher that runs the real one. On Windows this is
    for what the job object (`terminate_job`) could not end: none was
    made, or it would not terminate. Elsewhere the process must have been
    started in a session of its own.
    """
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            # Started in a session of its own, so its group id is its pid:
            # looked up after a waiting thread may have reaped it, it could
            # name nothing, or a process that took the pid since.
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception as e:
        debug_log(f"Process tree kill failed, killing the process alone: {e}", "tools")
    try:
        proc.kill()
    except Exception:
        pass


_KERNEL32 = None


def _kernel32():
    """kernel32 with the job-object calls typed, bound once.

    Binding takes the process loader lock, and a job object can be reached
    under a caller's lock: only the system call itself belongs there.
    A private instance, so no other module's argtypes are touched.
    """
    global _KERNEL32
    if _KERNEL32 is None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        _KERNEL32 = kernel32
    return _KERNEL32


def tie_to_this_process(proc: subprocess.Popen):
    """Windows: put the process, and everything it starts from now on, in
    a job object that dies with this process, so a daemon killed rather
    than stopped leaves nothing of it running. Returns the job handle, or
    None (elsewhere, or when it could not be made).
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = _kernel32()
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not (kernel32.SetInformationJobObject(
                    job, 9, ctypes.byref(limits), ctypes.sizeof(limits))  # extended limits
                and kernel32.AssignProcessToJobObject(job, int(proc._handle))):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            raise ctypes.WinError(error)
        return job
    except Exception as e:
        debug_log(f"Process not tied to a job object: {e}", "tools")
        return None


def terminate_job(job) -> bool:
    """Windows: kill every process in the job object at once.

    That includes a descendant whose parent has already exited, which a
    walk down from the top (`taskkill /T`) never reaches, and which keeps
    the process running for as long as it holds its output open. One
    system call, which queues the kills and returns, so it is safe under
    a caller's lock. True when it was made: walking the tree is then
    redundant.
    """
    if not job:
        return False
    try:
        return bool(_kernel32().TerminateJobObject(job, 1))
    except Exception as e:
        debug_log(f"Job object not terminated: {e}", "tools")
        return False


def release_job(job) -> None:
    """Close the job object: whatever the process left running goes too."""
    if not job:
        return
    try:
        _kernel32().CloseHandle(job)
    except Exception as e:
        debug_log(f"Job object not closed: {e}", "tools")
