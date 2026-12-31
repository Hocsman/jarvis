"""A round trip through a Windows clipboard, away from the developer's.

``test_dictation.py`` runs this script. The app empties the clipboard before it
writes, so on the developer's own whatever they had copied (a text, an image,
files) would be gone. Windows gives each window station a clipboard of its own:
the script moves to another station, writes there with the app's code, reads the
text back and returns. If it cannot move, it stops before writing.

It is given the text, and prints what it read back, the name of the station it
started on, and how many changes Windows counted on that one's clipboard
meanwhile.

The name keeps it out of the suite's collection.
"""

import ctypes
import json
import sys
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.dictation.dictation_engine import _clipboard_windows

CF_UNICODETEXT = 13
UOI_NAME = 2
WINSTA_ACCESSCLIPBOARD = 0x0004

# Not ``ctypes.windll``, where the app sets the types it needs: those set here
# must not stand in for one it forgot.
user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32.GetProcessWindowStation.restype = wintypes.HANDLE
user32.CreateWindowStationW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
]
user32.CreateWindowStationW.restype = wintypes.HANDLE
user32.SetProcessWindowStation.argtypes = [wintypes.HANDLE]
user32.GetUserObjectInformationW.argtypes = [
    wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD,
]
user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.GetClipboardData.argtypes = [wintypes.UINT]
user32.GetClipboardData.restype = wintypes.HANDLE
kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
kernel32.GlobalLock.restype = wintypes.LPVOID
kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]


def checked(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def name_of(station) -> str:
    name = ctypes.create_unicode_buffer(256)
    checked(user32.GetUserObjectInformationW(
        station, UOI_NAME, name, ctypes.sizeof(name), None,
    ))
    return name.value


def read_back() -> str:
    checked(user32.OpenClipboard(None))
    try:
        handle = checked(user32.GetClipboardData(CF_UNICODETEXT))
        text = ctypes.wstring_at(checked(kernel32.GlobalLock(handle)))
        kernel32.GlobalUnlock(handle)
        return text
    finally:
        user32.CloseClipboard()


started_on = checked(user32.GetProcessWindowStation())
changes = user32.GetClipboardSequenceNumber()

checked(user32.SetProcessWindowStation(
    checked(user32.CreateWindowStationW(None, 0, WINSTA_ACCESSCLIPBOARD, None))
))
_clipboard_windows(sys.argv[1])
read = read_back()

checked(user32.SetProcessWindowStation(started_on))
print(json.dumps({
    "read": read,
    "started_on": name_of(started_on),
    "changes_there": user32.GetClipboardSequenceNumber() - changes,
}))
