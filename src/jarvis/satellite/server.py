"""The two doors a satellite knocks on.

A device is given one address, the configuration one, written into it once. It
asks there where to talk, is told the WebSocket address and its key, and
connects. The key is in the configuration address too, so a stranger on the
same network finds neither door open.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from ..debug import debug_log
from .session import Session

VOICE_PATH = "/xiaozhi/v1/"
CONFIG_PATH = "/xiaozhi/ota/"
KEY_FILE = "satellite.key"

_LONGEST_BODY = 64 * 1024
_LONGEST_MESSAGE = 128 * 1024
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


def _same(given: str, key: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8", "replace"), key.encode("utf-8"))


def _utc_offset_minutes() -> int:
    return int((time.localtime().tm_gmtoff or 0) // 60)


class SatelliteServer:
    """Both doors, open from ``start`` to ``stop``."""

    def __init__(self, *, host: str, voice_port: int, config_port: int, key: str,
                 new_session: Callable[[Any, Optional[str]], Session]) -> None:
        self._host = host
        self._voice_port = voice_port
        self._config_port = config_port
        self._key = key
        self._new_session = new_session
        self._voice: Any = None
        self._config: Optional[ThreadingHTTPServer] = None
        self._sessions: "set[Session]" = set()
        self._sessions_lock = threading.Lock()

    @property
    def voice_port(self) -> int:
        return self._voice.socket.getsockname()[1]

    @property
    def config_port(self) -> int:
        return self._config.server_address[1]

    def start(self) -> None:
        """Open both doors, or neither. Raises OSError when a port is taken."""
        from websockets.sync.server import serve

        # The configuration door first: it is the one that can be closed
        # before it has served, which is what a taken voice port needs.
        self._config = self._open_config_door()
        try:
            self._voice = serve(
                self._talk, self._host, self._voice_port,
                process_request=self._let_in, max_size=_LONGEST_MESSAGE,
                compression=None,
                # A device whose battery died never says goodbye.
                close_timeout=2,
            )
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
        if self._voice is not None:
            self._voice.shutdown()
            self._voice = None
        if self._config is not None:
            self._config.shutdown()
            self._config.server_close()
            self._config = None

    def talking(self) -> bool:
        """Whether a device is connected, so in the middle of a conversation."""
        with self._sessions_lock:
            return bool(self._sessions)

    # ── The voice door ────────────────────────────────────────────────

    def _let_in(self, connection: Any, request: Any) -> Any:
        """Refuse whoever is not a satellite of hers, before any session."""
        caller = connection.remote_address[0]
        if not _is_nearby(caller):
            debug_log("satellite: refused, not on the local network", "satellite")
            return connection.respond(HTTPStatus.FORBIDDEN, "")
        if request.path.split("?")[0].rstrip("/") != VOICE_PATH.rstrip("/"):
            return connection.respond(HTTPStatus.NOT_FOUND, "")
        scheme, _, given = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not _same(given.strip(), self._key):
            debug_log("satellite: refused, wrong key", "satellite")
            return connection.respond(HTTPStatus.UNAUTHORIZED, "")
        return None

    def _talk(self, connection: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        session = self._new_session(connection, connection.request.headers.get("Protocol-Version"))
        with self._sessions_lock:
            self._sessions.add(session)
        print("📡 Satellite connected", flush=True)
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
                self._sessions.discard(session)
            print("📡 Satellite disconnected", flush=True)

    # ── The configuration door ────────────────────────────────────────

    def _open_config_door(self) -> ThreadingHTTPServer:
        door = self

        class Door(ThreadingHTTPServer):
            daemon_threads = True
            # On Windows this option lets two programs hold one port, and
            # which of them a device reaches is then anybody's guess.
            allow_reuse_address = os.name != "nt"

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def _answer(self) -> None:
                door._configure(self)

            do_GET = do_POST = _answer  # noqa: N815 - http.server contract

            def log_message(self, *_args: Any) -> None:
                # The default prints the path, and the path holds the key.
                pass

        return Door((self._host, self._config_port), Handler)

    def _configure(self, request: BaseHTTPRequestHandler) -> None:
        path = request.path.split("?")[0]
        given = path[len(CONFIG_PATH):].strip("/") if path.startswith(CONFIG_PATH) else ""
        if not _is_nearby(request.client_address[0]) or not _same(given, self._key):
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
        except (KeyError, TypeError, ValueError, OSError):
            return "0.0.0"
