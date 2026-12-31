"""The words a xiaozhi device and its server exchange, and nothing else.

Pure functions over bytes and dicts: no socket, no audio, no state. The
device side is documented in ``docs/websocket.md`` of 78/xiaozhi-esp32.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional

# What the server speaks at. The device announces what it records at.
DOWNLINK_RATE = 24000
FRAME_MS = 60

_TYPE_OPUS = 0
# version, type, reserved, timestamp, payload size: network byte order.
_V2 = struct.Struct("!HHIII")
# type, reserved, payload size.
_V3 = struct.Struct("!BBH")


@dataclass(frozen=True)
class Hello:
    """What a device says of itself when it connects."""

    version: int = 1
    sample_rate: int = 16000
    frame_ms: int = FRAME_MS
    # Whether it has tools of its own that it runs when asked (MCP).
    has_tools: bool = False


def parse_message(text: str) -> Optional[Dict[str, Any]]:
    """A control message as a dict, or None for anything that is not one."""
    try:
        message = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        return None
    return message


def _whole(value: Any, allowed: tuple, default: int) -> int:
    return value if type(value) is int and value in allowed else default


def parse_hello(message: Dict[str, Any], header_version: Optional[str] = None) -> Hello:
    """The device's hello. Anything it says that is not a value the protocol
    knows falls back to the protocol's default, so a strange hello costs
    quality rather than the connection."""
    audio = message.get("audio_params")
    audio = audio if isinstance(audio, dict) else {}
    features = message.get("features")
    version = message.get("version")
    if type(version) is not int and str(header_version or "").strip().isdigit():
        version = int(str(header_version).strip())
    return Hello(
        version=_whole(version, (1, 2, 3), 1),
        sample_rate=_whole(audio.get("sample_rate"), (8000, 12000, 16000, 24000, 48000), 16000),
        frame_ms=_whole(audio.get("frame_duration"), (20, 40, 60), FRAME_MS),
        has_tools=isinstance(features, dict) and features.get("mcp") is True,
    )


def pack_audio(opus: bytes, version: int, timestamp_ms: int = 0) -> bytes:
    """One Opus packet in the framing the device asked for."""
    if version == 2:
        return _V2.pack(2, _TYPE_OPUS, 0, timestamp_ms & 0xFFFFFFFF, len(opus)) + opus
    if version == 3:
        return _V3.pack(_TYPE_OPUS, 0, len(opus)) + opus
    return opus


def unpack_audio(data: bytes, version: int) -> Optional[bytes]:
    """The Opus packet in a binary frame, or None when it holds none.

    The announced size is checked against what arrived: a frame that lies
    about its length is dropped, never read past its end.
    """
    if version == 1:
        return data or None
    header = _V2 if version == 2 else _V3
    if len(data) < header.size:
        return None
    fields = header.unpack_from(data)
    kind = fields[1] if version == 2 else fields[0]
    size = fields[-1]
    payload = data[header.size:header.size + size]
    if kind != _TYPE_OPUS or not size or len(payload) != size:
        return None
    return payload


# ── Server to device ─────────────────────────────────────────────────────


def _message(session_id: str, kind: str, **fields: Any) -> str:
    return json.dumps({"session_id": session_id, "type": kind, **fields}, ensure_ascii=False)


def hello_reply(session_id: str) -> str:
    return _message(
        session_id, "hello", transport="websocket",
        audio_params={
            "format": "opus", "sample_rate": DOWNLINK_RATE,
            "channels": 1, "frame_duration": FRAME_MS,
        },
    )


def heard(session_id: str, text: str) -> str:
    """What he was heard saying, for the device's screen."""
    return _message(session_id, "stt", text=text)


def face(session_id: str, emotion: str) -> str:
    """The expression the device wears."""
    return _message(session_id, "llm", emotion=emotion, text="")


def speech(session_id: str, state: str, text: Optional[str] = None) -> str:
    """``start``, ``sentence_start`` (with its subtitle) or ``stop``."""
    extra = {} if text is None else {"text": text}
    return _message(session_id, "tts", state=state, **extra)


def alert(session_id: str, status: str, message: str, emotion: str = "sad") -> str:
    return _message(session_id, "alert", status=status, message=message, emotion=emotion)


# ── The device's own tools (``docs/mcp-protocol.md``) ────────────────────


def _request(session_id: str, number: int, method: str, params: Dict[str, Any]) -> str:
    """Its answer carries ``number``."""
    return _message(session_id, "mcp", payload={
        "jsonrpc": "2.0", "id": number, "method": method, "params": params})


def tool_call(session_id: str, number: int, tool: str, arguments: Dict[str, Any]) -> str:
    """Have the device run one of its tools."""
    return _request(session_id, number, "tools/call", {"name": tool, "arguments": arguments})


def photo_address(session_id: str, number: int, url: str, token: str) -> str:
    """Where the device is to post the photos it takes from now on. MCP's
    handshake carries it, and a device takes one at any time."""
    return _request(session_id, number, "initialize", {
        "capabilities": {"vision": {"url": url, "token": token}}})


@dataclass(frozen=True)
class ToolAnswer:
    """What came of a call: the text the tool returned, or why there is none."""

    number: int
    text: str = ""
    error: Optional[str] = None


def parse_tool_answer(message: Dict[str, Any]) -> Optional[ToolAnswer]:
    """The answer in an ``mcp`` message, or None when it answers no call."""
    payload = message.get("payload")
    if not isinstance(payload, dict) or "method" in payload or type(payload.get("id")) is not int:
        return None
    result = payload.get("result")
    if not isinstance(result, dict):
        return ToolAnswer(payload["id"], error=str(payload.get("error")))
    parts = result.get("content")
    text = "".join(part["text"] for part in (parts if isinstance(parts, list) else [])
                   if isinstance(part, dict) and isinstance(part.get("text"), str))
    return ToolAnswer(payload["id"], text)
