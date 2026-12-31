"""OpenAI-compatible implementation of :class:`LLMBackend`.

Targets any local server that exposes the OpenAI Chat Completions
shape: LM Studio, oMLX, llama.cpp's ``llama-server``, vLLM, LocalAI,
and similar. The wire shape differs from Ollama in three important
ways, all hidden inside this module so callers see one response
shape:

1. **Endpoints** are ``/chat/completions`` and ``/embeddings`` rather
   than ``/api/chat`` and ``/api/embeddings``. Model listing is at
   ``/models`` rather than ``/api/tags``.
2. **Streaming uses Server-Sent Events** (``data: {...}\\n\\n`` with a
   ``data: [DONE]`` terminator) instead of Ollama's JSON-lines.
3. **Tool-call arguments arrive as a JSON-encoded string**
   (``"{\\"x\\": 1}"``) rather than a dict; the reply engine expects
   a dict, so :meth:`chat` decodes them. The same method also lifts
   ``choices[0].message`` to top-level ``message`` so the engine's
   existing parsing path works without branching on provider.

The error handling and ``ToolsNotSupportedError`` semantics mirror
:class:`OllamaBackend` so callers get a single contract regardless of
which backend is active.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import base64
import json
import requests

from ..debug import debug_log
from .backend import (
    LLMBackend,
    ToolsNotSupportedError,
    strip_nonstandard_message_fields,
)


def _normalise_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Lift OpenAI's ``choices[0].message`` to top-level ``message``
    (matching Ollama's shape) and JSON-decode any tool-call arguments.

    If the server already returns Ollama's shape (some hybrid servers
    expose both endpoints), the response is passed through unchanged.

    Scope: this helper is OpenAI-shape-specific. A provider whose
    response shape differs needs its own normaliser inside its own
    backend module; sharing one would be more confusing than useful.
    Keep one normaliser per backend.
    """
    if "message" in data and isinstance(data["message"], dict):
        return data

    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            normalised = dict(data)
            decoded_msg = dict(msg)
            tool_calls = decoded_msg.get("tool_calls")
            if isinstance(tool_calls, list):
                decoded_calls: List[Dict[str, Any]] = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        decoded_calls.append(tc)
                        continue
                    decoded_tc = dict(tc)
                    func = decoded_tc.get("function")
                    if isinstance(func, dict):
                        decoded_func = dict(func)
                        args = decoded_func.get("arguments")
                        if isinstance(args, str):
                            try:
                                decoded_func["arguments"] = json.loads(args)
                            except (json.JSONDecodeError, ValueError):
                                # Leave as-is; the engine's content-mode
                                # parser may still recover something.
                                pass
                        decoded_tc["function"] = decoded_func
                    decoded_calls.append(decoded_tc)
                decoded_msg["tool_calls"] = decoded_calls
            normalised["message"] = decoded_msg
            return normalised

    return data


class OpenAICompatibleBackend(LLMBackend):
    """:class:`LLMBackend` implementation for OpenAI-compatible servers."""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or None
        # Provider-specific request fields merged into every chat payload
        # (e.g. OpenRouter's ``{"provider": {"sort": "throughput"}}`` to
        # pin the fastest upstream provider for a model served by several).
        # These are non-standard extensions to the OpenAI shape, so they're
        # opt-in via config rather than baked in. Never overrides the keys
        # the backend sets itself (model / messages / stream).
        self._extra_body: Dict[str, Any] = dict(extra_body or {})
        # One persistent HTTP session per backend: keeps the TCP + TLS
        # connection to the provider alive across calls (HTTP keep-alive)
        # so each request skips the handshake. On a remote cloud endpoint
        # that handshake is a large share of a short request's latency.
        self._session = requests.Session()

    def _apply_extra_body(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        for key, value in self._extra_body.items():
            payload.setdefault(key, value)
        return payload

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    # ── chat ───────────────────────────────────────────────────────────

    def direct(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        timeout_sec: float = 10.0,
        thinking: bool = False,
        num_ctx: int = 4096,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        images: Sequence[bytes] = (),
    ) -> Optional[str]:
        # ``num_ctx`` and ``thinking`` have no equivalent in the OpenAI
        # shape; servers that need a fixed context window configure it
        # at load time, and reasoning is a model attribute rather than
        # a request flag. Both are accepted for signature parity with
        # OllamaBackend and silently ignored here.
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        if images:
            messages[-1]["content"] = [
                *({"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64,"
                           + base64.standard_b64encode(jpeg).decode("ascii")}}
                  for jpeg in images),
                {"type": "text", "text": user_content},
            ]
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        try:
            with self._session.post(
                f"{self._base_url}/chat/completions",
                json=self._apply_extra_body(payload),
                headers=self._headers(),
                timeout=timeout_sec,
            ) as resp:
                resp.raise_for_status()
                data = resp.json()

            normalised = _normalise_response(data) if isinstance(data, dict) else None
            if normalised:
                msg = normalised.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                debug_log(
                    f"OpenAICompatibleBackend.direct: empty content from response keys={list(data.keys())}",
                    "llm",
                )
        except requests.exceptions.Timeout:
            debug_log(f"OpenAICompatibleBackend.direct: timeout after {timeout_sec}s", "llm")
            return None
        except requests.exceptions.HTTPError as e:
            body = ""
            if e.response is not None:
                try:
                    body = e.response.text[:500]
                except Exception:
                    body = ""
            status = e.response.status_code if e.response is not None else "?"
            debug_log(
                f"OpenAICompatibleBackend.direct: HTTP {status} body: {body}",
                "llm",
            )
            return None
        except Exception as e:
            debug_log(f"OpenAICompatibleBackend.direct: request failed — {e}", "llm")
            return None

        return None

    def streaming(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        on_token: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 30.0,
        thinking: bool = False,
    ) -> Optional[str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "stream": True,
        }

        try:
            with self._session.post(
                f"{self._base_url}/chat/completions",
                json=self._apply_extra_body(payload),
                headers=self._headers(),
                timeout=timeout_sec,
                stream=True,
            ) as resp:
                resp.raise_for_status()

                full_response: List[str] = []
                for raw in resp.iter_lines():
                    if not raw:
                        continue
                    line = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
                    if not line.startswith("data:"):
                        # SSE comments (``: ping``) and unrelated lines.
                        continue
                    payload_str = line[len("data:"):].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    if not isinstance(delta, dict):
                        continue
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        full_response.append(content)
                        if on_token:
                            on_token(content)

                result = "".join(full_response)
                return result if result.strip() else None
        except requests.exceptions.Timeout:
            return None
        except Exception:
            return None

    def _consume_chat_stream(
        self,
        resp: Any,
        on_token: Callable[[str], None],
    ) -> Dict[str, Any]:
        """Reassemble a streamed chat completion into the buffered shape.

        Content deltas are forwarded to ``on_token`` as they arrive and also
        accumulated; a reasoning model's ``reasoning_content`` deltas are
        accumulated only; tool-call deltas are keyed by ``index`` and their
        ``arguments`` fragments concatenated (a single call's JSON arrives
        split across chunks). The result is returned in the server's
        non-streaming ``{"choices": [{"message": ...}]}`` shape so the same
        :func:`_normalise_response` handles it — callers cannot tell the two
        paths apart, which keeps the reply engine's tool loop unchanged.

        A raising ``on_token`` never costs the reply: UI errors are swallowed
        so the fully accumulated message is still returned.
        """
        content: List[str] = []
        # A reasoning model's thinking, which the buffered answer carries as
        # the message's ``reasoning_content``. It is kept, never forwarded.
        reasoning: List[str] = []
        # index -> partial tool call (arguments accumulated as a string)
        tool_calls: Dict[int, Dict[str, Any]] = {}

        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue  # SSE comments (``: ping``) and unrelated lines
            payload_str = line[len("data:"):].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") if isinstance(chunk, dict) else None
            if not isinstance(choices, list) or not choices:
                continue
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if not isinstance(delta, dict):
                continue

            text = delta.get("content")
            if isinstance(text, str) and text:
                content.append(text)
                try:
                    on_token(text)
                except Exception as e:
                    debug_log(f"OpenAICompatibleBackend: on_token raised — {e}", "llm")

            thought = delta.get("reasoning_content")
            if isinstance(thought, str) and thought:
                reasoning.append(thought)

            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                func = tc.get("function")
                if isinstance(func, dict):
                    if func.get("name"):
                        slot["function"]["name"] = func["name"]
                    args = func.get("arguments")
                    if isinstance(args, str):
                        slot["function"]["arguments"] += args

        message: Dict[str, Any] = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        return {"choices": [{"message": message}]}

    @staticmethod
    def _encode_tool_call_arguments(
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """JSON-encode ``tool_calls[*].function.arguments`` in assistant messages.

        The OpenAI API spec requires ``arguments`` to be a JSON string, but
        ``normalise_openai_response`` decodes it to a dict for internal use.
        When that assistant message is sent back to the server on the next
        turn, we must re-encode it.
        """
        encoded_messages: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") != "assistant" or not isinstance(msg.get("tool_calls"), list):
                encoded_messages.append(msg)
                continue
            new_msg = dict(msg)
            new_tc_list = []
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    new_tc_list.append(tc)
                    continue
                new_tc = dict(tc)
                func = new_tc.get("function")
                if isinstance(func, dict):
                    new_func = dict(func)
                    args = new_func.get("arguments")
                    if isinstance(args, dict):
                        new_func["arguments"] = json.dumps(args)
                    new_tc["function"] = new_func
                new_tc_list.append(new_tc)
            new_msg["tool_calls"] = new_tc_list
            encoded_messages.append(new_msg)
        return encoded_messages

    def chat(
        self,
        chat_model: str,
        messages: List[Dict[str, Any]],
        timeout_sec: float = 30.0,
        extra_options: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        # Streaming is opt-in per call: it exists so a UI can render the reply
        # while it generates. The return value is identical either way.
        streaming = on_token is not None
        sanitised = strip_nonstandard_message_fields(messages)
        sanitised = self._encode_tool_call_arguments(sanitised)
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": sanitised,
            "stream": streaming,
        }
        if extra_options and isinstance(extra_options, dict):
            # ``temperature``, ``max_tokens``, ``top_p`` etc. live at the
            # payload root in the OpenAI shape, not under an ``options``
            # nest. Ollama-only knobs (``keep_alive``, ``num_ctx``,
            # ``num_predict``, ``think``) are silently dropped — they have
            # no equivalent in the OpenAI shape and would 400 against most
            # servers. Sampling fields nested under ``options`` are lifted
            # to the payload root.
            for key, value in extra_options.items():
                if key in {"keep_alive", "num_ctx", "num_predict", "think"}:
                    continue
                if key == "options" and isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        if inner_key in {"num_ctx", "num_predict"}:
                            continue
                        payload[inner_key] = inner_value
                else:
                    payload[key] = value
        if tools and isinstance(tools, list) and len(tools) > 0:
            payload["tools"] = tools

        try:
            with self._session.post(
                f"{self._base_url}/chat/completions",
                json=self._apply_extra_body(payload),
                headers=self._headers(),
                timeout=timeout_sec,
                stream=streaming,
            ) as resp:
                resp.raise_for_status()
                if streaming:
                    try:
                        data = self._consume_chat_stream(resp, on_token)
                    except requests.exceptions.ConnectionError:
                        # The server answered, then went quiet past the read
                        # timeout (requests reports that as a ConnectionError)
                        # or dropped the stream. It was reachable: this is the
                        # buffered path's read timeout, not a refusal.
                        print("  ⏱️ LLM stream stalled", flush=True)
                        debug_log("OpenAICompatibleBackend.chat: stream stalled or cut", "llm")
                        return None
                else:
                    data = resp.json()
            if isinstance(data, dict):
                return _normalise_response(data)
        except requests.exceptions.Timeout:
            print("  ⏱️ LLM request timed out", flush=True)
            return None
        except requests.exceptions.ConnectionError:
            # ConnectionError messages embed the configured URL via the
            # underlying urllib3 exception, which can leak account-bearing
            # query strings to stdout. Print only the failure mode and
            # bubble the exception so callers (e.g. the intent judge) can
            # distinguish "server unreachable" from a transient HTTP error.
            print("  ❌ LLM connection error", flush=True)
            raise
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 400 and tools:
                raise ToolsNotSupportedError(
                    f"Model {chat_model!r} returned HTTP 400 — native tools API not supported"
                )
            # ``str(e)`` includes "for url: <full URL>" — keep the status code
            # for diagnosis and drop the URL.
            status = e.response.status_code if e.response is not None else "?"
            print(f"  ❌ LLM HTTP error (status {status})", flush=True)
            # The response BODY is the provider's own error message (e.g.
            # "model X requires parameter Y", a rejected tool schema, etc.).
            # It carries no URL/token, so it's safe to surface for diagnosis
            # — without it a 400 is undebuggable.
            if e.response is not None:
                try:
                    debug_log(
                        f"OpenAICompatibleBackend.chat: HTTP {status} body: "
                        f"{e.response.text[:600]}",
                        "llm",
                    )
                except Exception:
                    pass
            return None
        except Exception as e:
            # Generic exception messages can carry whatever the caller embedded
            # (URLs, tokens). Print only the exception class so the user knows
            # *something* failed without leaking what.
            print(f"  ❌ LLM error ({type(e).__name__})", flush=True)
            return None

        return None

    # ── embeddings & discovery ────────────────────────────────────────

    def embed(
        self,
        text: str,
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[float]]:
        try:
            resp = self._session.post(
                f"{self._base_url}/embeddings",
                json={"model": model, "input": text},
                headers=self._headers(),
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            arr = data.get("data") if isinstance(data, dict) else None
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                vec = arr[0].get("embedding")
                if isinstance(vec, list):
                    return [float(x) for x in vec]
        except Exception:
            return None
        return None

    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        try:
            resp = self._session.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            arr = data.get("data", []) if isinstance(data, dict) else []
            names: List[str] = []
            for m in arr:
                if isinstance(m, dict):
                    name = m.get("id")
                    if isinstance(name, str) and name:
                        names.append(name)
            return names
        except Exception:
            return []

    def warm_up(
        self,
        model: str,
        timeout_sec: float = 60.0,
        keep_alive: str = "30m",
        prompt: Optional[Tuple[str, str]] = None,
    ) -> bool:
        """Establish the persistent session's connection and warm the
        provider ahead of the first real query.

        There's nothing to page into memory on a remote endpoint, but the
        first request to a cold connection pays the TLS handshake and the
        provider's routing/cold-start — on a cloud endpoint that's several
        seconds, the dominant share of the first reply's latency. Firing
        one minimal (1-token) request at startup absorbs that cost up front
        so the user's first query lands on a warm path. The session is
        reused (the backend is cached), so the warm connection persists.

        ``prompt`` is not sent: the request stays the one-token one,
        because whether the server keeps a computed prompt between requests
        is not something the OpenAI shape says, and a cloud endpoint would
        bill every token of it.
        """
        if not model:
            return False
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stream": False,
            }
            with self._session.post(
                f"{self._base_url}/chat/completions",
                json=self._apply_extra_body(payload),
                headers=self._headers(),
                timeout=timeout_sec,
            ) as resp:
                resp.raise_for_status()
                resp.json()
            return True
        except Exception as e:
            debug_log(f"OpenAICompatibleBackend.warm_up: {e}", "llm")
            return False
