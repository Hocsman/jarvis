"""How a device's photos come in.

A device does not hand a photo over the connection it was asked on: its
firmware posts it to an address it was given beforehand, and reports that
address's answer. So each photo she asks for opens the door to one upload,
under a token made for it, and only while she waits for it.

A photo is held in memory and nowhere else.
"""

from __future__ import annotations

import contextlib
import re
import secrets
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import BinaryIO, Callable, ContextManager, Dict, Iterator, Optional

from ..debug import debug_log

PHOTO_PATH = "/xiaozhi/photo/"

# The most a photo and its form may weigh. One of 320x240 is about 10 KB.
_LONGEST = 1024 * 1024
_LONGEST_LINE = 1024
_CHUNK_SIZE = re.compile(rb"([0-9A-Fa-f]{1,8})[ \t]*(?:;[^\r\n]*)?\r?\n")
_JPEG = b"\xff\xd8\xff"
_TAKEN = b'{"success": true}'


@dataclass(frozen=True)
class Expected:
    """A photo she is waiting for."""

    # Where the device is to post it, and what it is to show at the door.
    url: str
    token: str
    # The JPEG file, once it has come.
    photo: "Future[bytes]" = field(default_factory=Future)


# Opens the door to one photo, for as long as the context lasts.
ExpectPhoto = Callable[[], ContextManager[Expected]]


class PhotoDoor:
    """Takes in the photos she is waiting for, and nothing else."""

    def __init__(self) -> None:
        self._expected: Dict[str, Expected] = {}
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def expecting(self, url: str) -> Iterator[Expected]:
        expected = Expected(url, secrets.token_urlsafe(32))
        with self._lock:
            self._expected[expected.token] = expected
        try:
            yield expected
        finally:
            with self._lock:
                self._expected.pop(expected.token, None)

    def receive(self, request: BaseHTTPRequestHandler) -> None:
        """Answer a device that is posting a photo."""
        _scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        with self._lock:
            # Taken rather than looked up: it lets one photo in.
            expected = self._expected.pop(token.strip(), None)
        if expected is None:
            debug_log("satellite: a photo nobody waits for, refused", "satellite")
            request.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            photo = _picture_in(_unchunked(request.rfile), request.headers.get_boundary())
        except (OSError, ValueError) as e:
            debug_log(f"satellite: a photo that cannot be read, refused: {e!r}", "satellite")
            request.send_error(HTTPStatus.BAD_REQUEST)
            return
        expected.photo.set_result(photo)
        debug_log(f"satellite: a photo has come, {len(photo)} bytes", "satellite")
        # Answered at once: the device does nothing else until it is.
        request.send_response(HTTPStatus.OK)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(_TAKEN)))
        request.end_headers()
        request.wfile.write(_TAKEN)


def _unchunked(body: BinaryIO) -> bytes:
    """What a request sent in chunks holds, which ``http.server`` leaves to
    its handlers. The firmware sends no other kind: it posts the photo while
    it is still compressing it."""
    whole = bytearray()
    while True:
        size_line = _CHUNK_SIZE.fullmatch(body.readline(_LONGEST_LINE))
        if size_line is None:
            raise ValueError("not a chunk")
        size = int(size_line[1], 16)
        if len(whole) + size > _LONGEST:
            raise ValueError("too large")
        if not size:
            # To its very end: hung up on with something left unread, the
            # device may lose the answer.
            while body.readline(_LONGEST_LINE).strip():
                pass
            return bytes(whole)
        whole += body.read(size + 2)[:size]


def _picture_in(form: bytes, boundary: Optional[str]) -> bytes:
    """The JPEG file in the form a device posts."""
    if boundary:
        for part in form.split(b"--" + boundary.encode("latin-1")):
            headers, _, content = part.partition(b"\r\n\r\n")
            if b'name="file"' in headers and content.startswith(_JPEG):
                return content.removesuffix(b"\r\n")
    raise ValueError("no photo in it")
