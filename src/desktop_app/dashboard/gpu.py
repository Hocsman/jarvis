"""The graphics card's load and video memory, for the dashboard's stats card.

The cards are read through NVML, the monitoring library the NVIDIA driver
installs beside itself, called through ``ctypes``: no package of its own,
and nothing leaves the machine. A machine without it (no NVIDIA card, or
macOS) gives no reading, and the page shows placeholders.

See ``desktop_app.spec.md``, "Dashboard", "System stats".
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Callable, List, NamedTuple, Optional, Protocol, Sequence

from jarvis.debug import debug_log


class GpuReading(NamedTuple):
    util: int          # % of the last sample period a kernel ran
    mem_used: int      # bytes of video memory in use
    mem_total: int     # bytes of video memory


class NvmlError(Exception):
    """NVML could not be loaded, or answered a call with an error code."""


def combine(cards: Sequence[GpuReading]) -> Optional[GpuReading]:
    """One reading for the stats card: the busiest card's load, and the
    video memory of every card together. No card is no reading."""
    if not cards:
        return None
    return GpuReading(
        util=max(card.util for card in cards),
        mem_used=sum(card.mem_used for card in cards),
        mem_total=sum(card.mem_total for card in cards),
    )


def _library_paths() -> List[str]:
    """Where the driver puts NVML. On Windows the full path is named: a DLL
    named alone is searched for, and a copy planted on the way would be
    loaded into the app."""
    if sys.platform == "win32":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        return [
            os.path.join(system_root, "System32", "nvml.dll"),
            os.path.join(program_files, "NVIDIA Corporation", "NVSMI", "nvml.dll"),
        ]
    if sys.platform.startswith("linux"):
        return ["libnvidia-ml.so.1"]
    return []


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    """``nvmlMemory_t``: its ``used`` counts the memory the driver reserves."""
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _MemoryV2(ctypes.Structure):
    """``nvmlMemory_v2_t``: ``used`` leaves out what the driver reserves,
    as ``nvidia-smi`` and the Windows Task Manager count it."""
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_MEMORY_V2_VERSION = ctypes.sizeof(_MemoryV2) | (2 << 24)


class Nvml:
    """The few NVML calls the stats card makes."""

    def __init__(self, lib) -> None:
        self._lib = lib
        # Drivers before 510 have only the first memory call.
        try:
            self._memory_v2 = lib.nvmlDeviceGetMemoryInfo_v2
        except AttributeError:
            self._memory_v2 = None

    @classmethod
    def load(cls, paths: Optional[Sequence[str]] = None) -> "Nvml":
        """Load and initialise the driver's NVML, from the first of
        ``paths`` (the driver's own, by default) that loads."""
        for path in (_library_paths() if paths is None else paths):
            if os.path.isabs(path) and not os.path.isfile(path):
                continue
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            nvml = cls(lib)
            nvml._check(lib.nvmlInit_v2())
            return nvml
        raise NvmlError("no NVIDIA driver library")

    @staticmethod
    def _check(code: int) -> None:
        if code != 0:
            raise NvmlError(f"NVML error {code}")

    def handles(self) -> list:
        """A handle for each card the driver sees."""
        count = ctypes.c_uint()
        self._check(self._lib.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        handles = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            self._check(self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)))
            handles.append(handle)
        return handles

    def read(self, handle) -> GpuReading:
        util = _Utilization()
        self._check(self._lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)))
        if self._memory_v2 is not None:
            memory = _MemoryV2(version=_MEMORY_V2_VERSION)
            self._check(self._memory_v2(handle, ctypes.byref(memory)))
        else:
            memory = _Memory()
            self._check(self._lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
        return GpuReading(util=int(util.gpu), mem_used=int(memory.used), mem_total=int(memory.total))


class _Cards(Protocol):
    def handles(self) -> list: ...
    def read(self, handle) -> GpuReading: ...


class GpuReader:
    """Reads the cards at each stats tick, on the bridge's thread.

    NVML is opened on the first read. A machine where it cannot be loaded
    or opened is not asked again until the app restarts: the driver it
    lacks does not appear while the app runs. Once it is open, listing the
    cards or reading one that fails gives no reading for that tick, and
    the next tick asks again.
    """

    def __init__(self, open_nvml: Callable[[], _Cards] = Nvml.load) -> None:
        self._open_nvml = open_nvml
        self._cards: Optional[_Cards] = None
        self._handles: Optional[list] = None
        self._unavailable = False
        self._failing = False

    def read(self) -> Optional[GpuReading]:
        if self._unavailable:
            return None
        if self._cards is None:
            try:
                self._cards = self._open_nvml()
            except Exception as exc:
                self._unavailable = True
                debug_log(f"dashboard GPU: NVIDIA driver not found or not opened ({exc}); the rows stay empty", "desktop")
                return None
        try:
            if self._handles is None:
                self._handles = self._cards.handles()
                debug_log(f"dashboard GPU: reading {len(self._handles)} NVIDIA card(s) through NVML", "desktop")
            reading = combine([self._cards.read(handle) for handle in self._handles])
        except Exception as exc:
            if not self._failing:
                debug_log(f"dashboard GPU: no answer from the cards ({exc}); asking again next tick", "desktop")
            self._failing = True
            return None
        if self._failing:
            debug_log("dashboard GPU: the cards answer again", "desktop")
            self._failing = False
        return reading
