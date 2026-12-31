"""The two doors a satellite knocks on.

A device is given one address, the configuration one, written into it once. It
asks there where to talk, is told the WebSocket address and its key, and
connects. The key is in the configuration address too, so a stranger on the
same network finds neither door open. The photos she asks a device for come in
by the configuration door (``photos.py``).

Whoever knocks costs a thread before the key is asked for. Each door has a
doorstep that holds only so many callers, for only so long.
"""

from __future__ import annotations

import errno
import hmac
import io
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import sys
import threading
import time
from collections import deque
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Tuple

from ..debug import debug_log
from .photos import PHOTO_PATH, ExpectPhoto, PhotoDoor
from .session import Session

VOICE_PATH = "/xiaozhi/v1/"
CONFIG_PATH = "/xiaozhi/ota/"
KEY_FILE = "satellite.key"

_LONGEST_BODY = 64 * 1024
_LONGEST_MESSAGE = 128 * 1024
# Callers a door holds at once, those of them that may share an address, and
# how long each has to ask for what it came for.
_AT_ONCE = 16
_FROM_ONE_ADDRESS = 4
_ASK_WITHIN_SEC = 10.0
# Longest the doors are waited for as they close: her memory is saved after.
_STOP_WAIT_SEC = 3.0
_HOST = re.compile(r"^(?P<name>[A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\])(?::\d+)?$")


def key_path(cfg: Any) -> Path:
    """Beside the database, with the rest of what belongs to him."""
    return Path(cfg.db_path).expanduser().parent / KEY_FILE


def read_or_create_key(path: Path) -> str:
    """The key devices present, made on first use and kept."""
    try:
        key = path.read_text(encoding="utf-8").strip()
        if key:
            return key
    except FileNotFoundError:
        pass
    except UnicodeDecodeError:
        # The error itself carries what the file holds.
        raise ValueError(
            f"{path.name} cannot be read, delete it to have a new key made") from None
    key = secrets.token_urlsafe(24)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(key + "\n")
    return key


def local_address() -> Optional[str]:
    """This computer's address on the local network, or None.

    Connecting a datagram socket picks the route and sends nothing.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
        except OSError:
            return None
    return address if _is_nearby(address) else None


def config_url(host: str, port: int, key: str) -> str:
    return f"http://{host}:{port}{CONFIG_PATH}{key}/"


def _is_nearby(address: str) -> bool:
    """Whether a caller is on this machine or a private network."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _must_be_free(port: int) -> None:
    """Raise OSError when another program holds ``port``, at any address.

    Windows lets a port be opened on every IPv4 address beside a program that
    holds it on the IPv6 side, as Docker does, or on the loopback alone, and
    which of the two is then reached depends on who calls. Elsewhere, opening
    the port is enough to learn that it is taken.
    """
    if os.name != "nt":
        return
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            probe.bind(("::", port))
    except OSError as e:
        # Any other error is a machine without IPv6, where opening the port
        # tells whether it is free.
        if e.errno == errno.EADDRINUSE:
            raise OSError(e.errno, f"port {port} is used by another program") from None


class _Doorstep:
    """The callers one door is holding: from nearby, and only so many."""

    def __init__(self) -> None:
        self._callers: Dict[Any, str] = {}
        self._lock = threading.Lock()

    def admits(self, caller: Any, address: str) -> bool:
        """Whether ``caller`` may come in. Held until ``lets_go``."""
        with self._lock:
            neighbours = sum(known == address for known in self._callers.values())
            if not _is_nearby(address):
                why = "not on the local network"
            elif len(self._callers) >= _AT_ONCE or neighbours >= _FROM_ONE_ADDRESS:
                why = "too many callers at once"
            else:
                self._callers[caller] = address
                return True
        debug_log(f"satellite: refused, {why}", "satellite")
        return False

    def lets_go(self, caller: Any) -> None:
        with self._lock:
            self._callers.pop(caller, None)


class _VoicePort(socket.socket):
    """The voice door's port. It hands over the callers its doorstep admits.

    The library takes any error met here for the end of the door, so one
    caller lost is dealt with here and the next one waited for.
    """

    def __init__(self, host: str, port: int, doorstep: _Doorstep) -> None:
        opened = socket.create_server((host, port))
        super().__init__(opened.family, opened.type, opened.proto, fileno=opened.detach())
        # Bounded, so that turning callers away never outlasts the door.
        self.settimeout(0.5)
        self._doorstep = doorstep

    def accept(self) -> Tuple[socket.socket, Any]:
        while True:
            try:
                caller, address = super().accept()
            except OSError as e:
                if self.fileno() < 0:
                    raise  # The door is closed.
                if not isinstance(e, TimeoutError):
                    debug_log(f"satellite: a caller was lost at the door: {e!r}", "satellite")
                    time.sleep(0.05)
                continue
            if self._doorstep.admits(caller, address[0]):
                return caller, address
            caller.close()


class _InTime(io.RawIOBase):
    """What a caller sends, for as long as it has to send it.

    The socket's own timeout starts again at every byte, so a caller sending
    one now and then would never be too slow for it.
    """

    def __init__(self, caller: socket.socket, seconds: float) -> None:
        self._caller = caller
        self._until = time.monotonic() + seconds

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        left = self._until - time.monotonic()
        if left <= 0:
            raise TimeoutError("too long asking")
        self._caller.settimeout(left)
        return self._caller.recv_into(buffer)


def _same(given: str, key: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8", "replace"), key.encode("utf-8"))


def _utc_offset_minutes() -> int:
    return int((time.localtime().tm_gmtoff or 0) // 60)


class SatelliteServer:
    """Both doors, open from ``start`` to ``stop``."""

    def __init__(self, *, host: str, voice_port: int, config_port: int, key: str,
                 new_session: Callable[
                     [Any, Mapping[str, str], Optional[ExpectPhoto]], Session]) -> None:
        self._host = host
        self._voice_port = voice_port
        self._config_port = config_port
        self._key = key
        self._new_session = new_session
        self._photos = PhotoDoor()
        self._voice: Any = None
        self._config: Optional[ThreadingHTTPServer] = None
        # The devices connected, each with when it came, and when the last
        # ones to leave came and left (``time.time()``).
        self._sessions: "Dict[Session, float]" = {}
        self._gone: "Deque[Tuple[float, float]]" = deque(maxlen=16)
        self._sessions_lock = threading.Lock()

    @property
    def voice_port(self) -> int:
        return self._voice.socket.getsockname()[1]

    @property
    def config_port(self) -> int:
        return self._config.server_address[1]

    def start(self) -> None:
        """Open both doors, or neither. Raises OSError when a port is taken."""
        for port in (self._config_port, self._voice_port):
            _must_be_free(port)
        # The configuration door first: it is the one that can be closed
        # before it has served, which is what a taken voice port needs.
        self._config = self._open_config_door()
        try:
            self._voice = self._open_voice_door()
        except OSError:
            self._config.server_close()
            self._config = None
            raise
        for name, door in (("satellite-voice-door", self._voice),
                           ("satellite-config-door", self._config)):
            threading.Thread(target=door.serve_forever, name=name, daemon=True).start()

    def stop(self) -> None:
        with self._sessions_lock:
            sessions = list(self._sessions)
        for session in sessions:
            session.close()
        # The voice door closes once its last caller has gone, and one who
        # says nothing is in no hurry.
        closing = threading.Thread(
            target=self._close_doors, name="satellite-doors-closing", daemon=True)
        closing.start()
        closing.join(_STOP_WAIT_SEC)
        if closing.is_alive():
            debug_log("satellite: a caller is still at the door, left there", "satellite")

    def _close_doors(self) -> None:
        config, self._config = self._config, None
        if config is not None:
            config.shutdown()
            config.server_close()
        voice, self._voice = self._voice, None
        if voice is not None:
            voice.shutdown()

    def conversation_with(self, device: str) -> Optional[Session]:
        """The one ``device`` is in, None while it is not connected. It may
        have come back before its last one was found to be over."""
        with self._sessions_lock:
            its = [session for session in self._sessions if session.device == device]
        return its[-1] if its else None

    def talking(self) -> bool:
        """Whether a device is connected, so in the middle of a conversation."""
        with self._sessions_lock:
            return bool(self._sessions)

    def had_the_floor(self, started: float, ended: float) -> bool:
        """Whether a device was in a conversation during any part of what was
        heard from ``started`` to ``ended`` (``time.time()``)."""
        with self._sessions_lock:
            conversations = [*self._gone, *((came, math.inf) for came in self._sessions.values())]
        return any(came < ended and started < left for came, left in conversations)

    # ── The voice door ────────────────────────────────────────────────

    def _open_voice_door(self) -> Any:
        from websockets.sync.server import serve

        doorstep = _Doorstep()
        voice = serve(
            self._talk, sock=_VoicePort(self._host, self._voice_port, doorstep),
            process_request=self._let_in, max_size=_LONGEST_MESSAGE,
            compression=None, open_timeout=_ASK_WITHIN_SEC,
            # A device whose battery died never says goodbye.
            close_timeout=2,
        )
        receive = voice.handler

        def receive_then_let_go(caller: socket.socket, address: Any) -> None:
            try:
                receive(caller, address)
            finally:
                doorstep.lets_go(caller)

        voice.handler = receive_then_let_go
        return voice

    def _let_in(self, connection: Any, request: Any) -> Any:
        """Refuse whoever is not a satellite of hers, before any session."""
        if request.path.split("?")[0].rstrip("/") != VOICE_PATH.rstrip("/"):
            return connection.respond(HTTPStatus.NOT_FOUND, "")
        scheme, _, given = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not _same(given.strip(), self._key):
            debug_log("satellite: refused, wrong key", "satellite")
            return connection.respond(HTTPStatus.UNAUTHORIZED, "")
        return None

    def _talk(self, connection: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        headers = connection.request.headers
        session = self._new_session(connection, headers, self._photos_from(headers))
        with self._sessions_lock:
            self._sessions[session] = time.time()
        print("📡 Satellite connected: what is said now is for it", flush=True)
        try:
            while True:
                try:
                    message = connection.recv(timeout=1.0)
                except TimeoutError:
                    message = None
                if isinstance(message, str):
                    session.on_text(message)
                elif message is not None:
                    session.on_audio(message)
                session.tick()
        except ConnectionClosed:
            pass
        finally:
            session.close()
            with self._sessions_lock:
                self._gone.append((self._sessions.pop(session), time.time()))
            print("📡 Satellite disconnected", flush=True)

    def _photos_from(self, headers: Mapping[str, str]) -> Optional[ExpectPhoto]:
        # The name it used to reach the voice door reaches the other one too.
        host = _HOST.match(headers.get("Host", ""))
        if host is None:
            return None
        return partial(
            self._photos.expecting, f"http://{host['name']}:{self.config_port}{PHOTO_PATH}")

    # ── The configuration door ────────────────────────────────────────

    def _open_config_door(self) -> ThreadingHTTPServer:
        door = self
        doorstep = _Doorstep()

        class Door(ThreadingHTTPServer):
            daemon_threads = True
            # On Windows this option lets two programs hold one port, and
            # which of them a device reaches is then anybody's guess.
            allow_reuse_address = os.name != "nt"

            def verify_request(self, request: Any, client_address: Any) -> bool:
                return doorstep.admits(request, client_address[0])

            def shutdown_request(self, request: Any) -> None:
                # Called for every caller, whatever became of the request.
                doorstep.lets_go(request)
                super().shutdown_request(request)

            def handle_error(self, request: Any, client_address: Any) -> None:
                # The default prints a traceback for each caller who hangs up.
                error = sys.exc_info()[0]
                debug_log("satellite: configuration request lost: "
                          f"{error.__name__ if error else 'unknown'}", "satellite")

        class Handler(BaseHTTPRequestHandler):
            def setup(self) -> None:
                super().setup()
                self.rfile = io.BufferedReader(_InTime(self.connection, _ASK_WITHIN_SEC))

            def do_GET(self) -> None:  # noqa: N802 - http.server contract
                door._configure(self)

            def do_POST(self) -> None:  # noqa: N802 - http.server contract
                if self.path == PHOTO_PATH:
                    door._photos.receive(self)
                else:
                    door._configure(self)

            def log_message(self, *_args: Any) -> None:
                # The default prints the path, and the path holds the key.
                pass

        return Door((self._host, self._config_port), Handler)

    def _configure(self, request: BaseHTTPRequestHandler) -> None:
        path = request.path.split("?")[0]
        given = path[len(CONFIG_PATH):].strip("/") if path.startswith(CONFIG_PATH) else ""
        if not _same(given, self._key):
            debug_log("satellite: configuration refused", "satellite")
            request.send_error(HTTPStatus.NOT_FOUND)
            return
        host = _HOST.match(request.headers.get("Host", ""))
        if host is None:
            request.send_error(HTTPStatus.BAD_REQUEST)
            return
        body = json.dumps({
            # The address it used to reach this door is one it can reach.
            "websocket": {
                "url": f"ws://{host['name']}:{self.voice_port}{VOICE_PATH}",
                "token": self._key,
            },
            "server_time": {
                "timestamp": int(time.time() * 1000),
                "timezone_offset": _utc_offset_minutes(),
            },
            # Its own version back: there is never an update to install.
            "firmware": {"version": self._firmware_version(request), "url": ""},
        }).encode("utf-8")
        request.send_response(HTTPStatus.OK)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)
        debug_log("satellite: configuration given", "satellite")

    @staticmethod
    def _firmware_version(request: BaseHTTPRequestHandler) -> str:
        try:
            size = int(request.headers.get("Content-Length") or 0)
            if not 0 < size <= _LONGEST_BODY:
                return "0.0.0"
            described = json.loads(request.rfile.read(size))
            return str(described["application"]["version"])[:32]
        except (KeyError, TypeError, ValueError, OSError, RecursionError):
            return "0.0.0"
