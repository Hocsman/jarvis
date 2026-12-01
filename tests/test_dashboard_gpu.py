"""The graphics card's load on the dashboard's stats card.

The cards are read through NVML, the library the NVIDIA driver installs
beside itself (``desktop_app.spec.md``, "Dashboard", "System stats"). A
machine without it, or a card that does not answer, gives no reading,
never an error and never a zero.
"""

from __future__ import annotations

import os
import sys

import pytest

from desktop_app.dashboard.gpu import GpuReader, GpuReading, Nvml, NvmlError, combine

pytestmark = pytest.mark.unit

GiB = 2 ** 30


class _Cards:
    """Stands in for NVML: a list of cards, each answering with a reading
    or raising when it is told to fail."""

    def __init__(self, readings):
        self.readings = list(readings)
        self.failing = False
        self.listing_fails = False

    def handles(self):
        if self.listing_fails:
            raise NvmlError("NVML error 15")
        return list(range(len(self.readings)))

    def read(self, handle):
        if self.failing:
            raise NvmlError("NVML error 15")
        return self.readings[handle]


class TestOneReadingForAllTheCards:

    def test_the_busiest_card_gives_the_load_and_the_memory_is_added_up(self) -> None:
        cards = [GpuReading(12, 2 * GiB, 8 * GiB), GpuReading(80, 6 * GiB, 16 * GiB)]

        reading = combine(cards)

        assert reading.util == max(card.util for card in cards)
        assert reading.mem_used == sum(card.mem_used for card in cards)
        assert reading.mem_total == sum(card.mem_total for card in cards)

    def test_no_card_is_no_reading(self) -> None:
        assert combine([]) is None


class TestTheReader:

    def test_a_card_is_read(self) -> None:
        card = GpuReading(57, 11 * GiB, 16 * GiB)

        assert GpuReader(open_nvml=lambda: _Cards([card])).read() == card

    def test_without_the_nvidia_library_there_is_no_reading_and_no_error(self) -> None:
        def no_library():
            raise NvmlError("no NVIDIA driver library")

        reader = GpuReader(open_nvml=no_library)

        assert [reader.read() for _ in range(3)] == [None, None, None]

    def test_a_driver_that_could_not_be_opened_is_not_asked_again(self) -> None:
        """The driver it lacks does not appear while the app runs, so a
        library that later would open is still not read until a restart."""
        card = GpuReading(57, 11 * GiB, 16 * GiB)
        opened = []

        def opens_the_second_time():
            opened.append(True)
            if len(opened) == 1:
                raise NvmlError("no NVIDIA driver library")
            return _Cards([card])

        reader = GpuReader(open_nvml=opens_the_second_time)

        assert [reader.read() for _ in range(3)] == [None, None, None]

    def test_a_driver_with_no_card_gives_no_reading(self) -> None:
        reader = GpuReader(open_nvml=lambda: _Cards([]))

        assert [reader.read() for _ in range(2)] == [None, None]

    def test_cards_that_could_not_be_listed_are_listed_again_at_the_next_tick(self) -> None:
        card = GpuReading(30, 4 * GiB, 16 * GiB)
        cards = _Cards([card])
        reader = GpuReader(open_nvml=lambda: cards)

        cards.listing_fails = True
        missed = reader.read()
        cards.listing_fails = False

        assert missed is None
        assert reader.read() == card

    def test_a_card_that_does_not_answer_gives_no_reading_until_it_answers_again(self) -> None:
        card = GpuReading(30, 4 * GiB, 16 * GiB)
        cards = _Cards([card])
        reader = GpuReader(open_nvml=lambda: cards)

        cards.failing = True
        missed = reader.read()
        cards.failing = False

        assert missed is None
        assert reader.read() == card


class _DriverBefore510:
    """A driver library with only NVML's first memory call. Each call fills
    the structure it is handed by reference, as the driver does."""

    def nvmlDeviceGetUtilizationRates(self, handle, utilization):
        utilization._obj.gpu = 40
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, memory):
        memory._obj.total, memory._obj.free, memory._obj.used = 8 * GiB, 6 * GiB, 2 * GiB
        return 0


# ``nvmlMemory_v2`` in nvml.h: NVML_STRUCT_VERSION(Memory, 2), the size of
# nvmlMemory_v2_t (40 bytes) with the version in the top byte. The driver
# refuses a structure that carries another.
_NVML_MEMORY_V2 = 0x02000028


class _Driver510:
    """A driver library from 510 on, with the second memory call. Its
    ``used`` leaves out what the driver reserves; a structure that does not
    carry nvml.h's version is refused, as the driver refuses it."""

    reserved = GiB // 4

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = 2
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = 0x100 + index.value
        return 0

    def nvmlDeviceGetUtilizationRates(self, handle, utilization):
        utilization._obj.gpu = 65
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, handle, memory):
        if memory._obj.version != _NVML_MEMORY_V2:
            return 25  # NVML_ERROR_ARGUMENT_VERSION_MISMATCH
        memory._obj.total = 16 * GiB
        memory._obj.reserved = self.reserved
        memory._obj.used = 3 * GiB
        memory._obj.free = 16 * GiB - self.reserved - 3 * GiB
        return 0


class TestTheDriversOwnLibrary:

    def test_a_driver_from_510_on_gives_the_memory_in_use_without_what_it_reserves(self) -> None:
        reading = Nvml(_Driver510()).read(handle=None)

        assert reading == GpuReading(65, 3 * GiB, 16 * GiB)

    def test_each_card_the_driver_sees_is_listed(self) -> None:
        assert len(Nvml(_Driver510()).handles()) == 2

    def test_a_driver_with_only_the_first_memory_call_is_still_read(self) -> None:
        assert Nvml(_DriverBefore510()).read(handle=None) == GpuReading(40, 2 * GiB, 8 * GiB)

    def test_a_library_that_is_not_there_is_no_nvml(self, tmp_path) -> None:
        with pytest.raises(NvmlError):
            Nvml.load(paths=[str(tmp_path / "nvml.dll")])

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows searches for a DLL named alone")
    def test_on_windows_the_library_is_named_by_its_full_path(self) -> None:
        """A DLL named alone is searched for, and a planted copy could be
        loaded into the app; the driver's own folder is named instead."""
        from desktop_app.dashboard.gpu import _library_paths

        paths = _library_paths()

        assert paths and all(os.path.isabs(path) for path in paths)


def _real_nvml():
    try:
        return Nvml.load()
    except NvmlError:
        return None


class TestARealCard:
    """Runs only where an NVIDIA driver is installed."""

    def test_the_driver_gives_a_reading_that_holds_together(self) -> None:
        if _real_nvml() is None:
            pytest.skip("no NVIDIA driver on this machine")

        reading = GpuReader().read()

        assert reading is not None
        assert 0 <= reading.util <= 100
        # An idle card with no display can have nothing in use.
        assert 0 <= reading.mem_used <= reading.mem_total
        # A card has at least a gigabyte and less than a terabyte: a
        # structure read with the wrong layout gives neither.
        assert GiB <= reading.mem_total < 1024 * GiB
