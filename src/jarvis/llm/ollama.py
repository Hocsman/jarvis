"""Ollama implementation of :class:`LLMBackend`.

HTTP calls against ``/api/chat``, ``/api/embeddings``, ``/api/tags`` and
``/api/generate`` (the warm-up ping; a warm-up given a prompt goes to
``/api/chat``), native tool calling with the
``tools`` parameter (Ollama 0.4+), and fail-soft error handling (return
``None`` on timeouts / connection errors; :class:`ToolsNotSupportedError`
on HTTP 400 with tools).
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import base64
import json
import math
import os
import re
import requests

from ..debug import debug_log
from .backend import (
    CHAT_NUM_CTX,
    LLMBackend,
    ToolsNotSupportedError,
    strip_nonstandard_message_fields,
)

# The context window of a :meth:`OllamaBackend.direct` call left at its
# default. A prompted warm-up asks for the same one, or Ollama would load
# the model again for the first real call.
_DIRECT_NUM_CTX = 4096

# A residency as Ollama reads it: whole seconds, or a Go duration (a sign,
# then number-unit pairs such as ``24h`` or ``1h30m``).
_WHOLE_SECONDS_RE = re.compile(r"[-+]?\d+")
_GO_DURATION_RE = re.compile(r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ns|us|µs|μs|ms|s|m|h))+")
_GO_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|μs|ms|s|m|h)")
_GO_UNIT_SECONDS = {
    "ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0,
}


def _keep_alive_seconds(value: str) -> Optional[float]:
    """Seconds Ollama keeps a model for ``value``, read the way it reads
    ``OLLAMA_KEEP_ALIVE``: whole seconds or a Go duration, a negative one
    meaning for ever (``inf``). ``None`` when it is neither."""
    text = (value or "").strip()
    if _WHOLE_SECONDS_RE.fullmatch(text):
        seconds = float(int(text))
    elif _GO_DURATION_RE.fullmatch(text):
        seconds = sum(
            float(number) * _GO_UNIT_SECONDS[unit]
            for number, unit in _GO_DURATION_PART_RE.findall(text)
        )
        if text.startswith("-"):
            seconds = -seconds
    else:
        return None
    return math.inf if seconds < 0 else seconds


def at_least_server_keep_alive(keep_alive: str) -> str:
    """``keep_alive``, or the residency the Ollama server is set to when that
    one is longer.

    A request that names a residency replaces the server's own for the model
    it loads, so asking for less would cut short what the user set. The
    server's is ``OLLAMA_KEEP_ALIVE`` in this process's environment, the
    variable Ollama reads on the machine it runs on; unset or unreadable, it
    changes nothing. It is returned as a duration the API reads: a request's
    ``keep_alive`` string needs a unit, which whole seconds lack.
    """
    server = os.environ.get("OLLAMA_KEEP_ALIVE", "").strip()
    server_seconds = _keep_alive_seconds(server)
    own_seconds = _keep_alive_seconds(keep_alive)
    if server_seconds is None or own_seconds is None or server_seconds <= own_seconds:
        return keep_alive
    return f"{server}s" if _WHOLE_SECONDS_RE.fullmatch(server) else server


def extract_text_from_response(data: Dict[str, Any]) -> Optional[str]:
    """Extract text from an LLM chat response across known shapes.

    Handles Ollama's ``message.content`` shape and the OpenAI-style
    ``choices[0].message.content`` / ``choices[0].text`` fallbacks so
    callers do not need to special-case responses that come back from
    OpenAI-compatible runtimes proxied through Ollama.
    """
    if "message" in data and isinstance(data["message"], dict):
        content = data["message"].get("content")
        if isinstance(content, str):
            return content

    if "choices" in data and isinstance(data["choices"], list) and len(data["choices"]) > 0:
        choice = data["choices"][0]
        if isinstance(choice, dict):
            if "message" in choice and isinstance(choice["message"], dict):
                content = choice["message"].get("content")
                if isinstance(content, str):
                    return content
            elif "text" in choice:
                content = choice["text"]
                if isinstance(content, str):
                    return content

    if "content" in data:
        content = data["content"]
        if isinstance(content, str):
            return content

    return None


class OllamaBackend(LLMBackend):
    """:class:`LLMBackend` implementation that talks to a local Ollama server."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    @property
    def base_url(self) -> str:
        return self._base_url

    # ── chat ───────────────────────────────────────────────────────────

    @staticmethod
    def _direct_payload(
        chat_model: str,
        system_prompt: str,
        user_content: str,
        thinking: bool = False,
        num_ctx: int = _DIRECT_NUM_CTX,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        images: Sequence[bytes] = (),
    ) -> Dict[str, Any]:
        """The ``/api/chat`` body of a :meth:`direct` call.

        Shared with the prompted :meth:`warm_up`, which has to send the
        same request: the same messages under the same template, and the
        same ``num_ctx``, since Ollama loads a model again for another
        context size and the computed prompt goes with the old one.
        """
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        if images:
            messages[-1]["images"] = [
                base64.standard_b64encode(jpeg).decode("ascii") for jpeg in images]

        options: Dict[str, Any] = {"num_ctx": num_ctx}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            # Ollama spells the generation cap ``num_predict``.
            options["num_predict"] = max_tokens

        return {
            "model": chat_model,
            "messages": messages,
            "stream": False,
            "cache_prompt": True,
            "options": options,
            "think": thinking,
        }

    def direct(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        timeout_sec: float = 10.0,
        thinking: bool = False,
        num_ctx: int = _DIRECT_NUM_CTX,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        images: Sequence[bytes] = (),
    ) -> Optional[str]:
        """Direct LLM call without temporal context, location, or other
        ``ask_coach`` features.

        ``num_ctx`` controls Ollama's context window for this call.
        Default 4096 is fine for small classification-shaped passes;
        callers that assemble richer prompts (planner with dialogue +
        memory + tool catalogue) should pass a larger value to avoid
        silent truncation.

        ``temperature`` is forwarded to Ollama when set. Pass ``0.0``
        for classification / extraction calls where determinism beats
        creativity — Ollama defaults to ~0.8 otherwise, which can
        flake small models on rule-following tasks (e.g. the knowledge
        extractor's banned-form list).
        """
        payload = self._direct_payload(
            chat_model, system_prompt, user_content,
            thinking=thinking, num_ctx=num_ctx,
            temperature=temperature, max_tokens=max_tokens, images=images,
        )

        try:
            with requests.post(
                f"{self._base_url}/api/chat", json=payload, timeout=timeout_sec
            ) as resp:
                resp.raise_for_status()
                data = resp.json()

            if isinstance(data, dict):
                content = extract_text_from_response(data)
                if isinstance(content, str) and content.strip():
                    return content
                debug_log(
                    f"OllamaBackend.direct: empty content from response keys={list(data.keys())}",
                    "llm",
                )
        except requests.exceptions.Timeout:
            debug_log(f"OllamaBackend.direct: timeout after {timeout_sec}s", "llm")
            return None
        except Exception as e:
            debug_log(f"OllamaBackend.direct: request failed — {e}", "llm")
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
        """Streaming LLM call that invokes ``on_token`` for each token
        received. Returns the complete response text, or ``None`` on
        error / empty stream.

        Uses ``with requests.post(...)`` so the streaming response (and
        the underlying TCP connection) is released even if iteration
        exits early via an exception or the caller stops consuming.
        Without this, an aborted stream pinned the connection until GC,
        which could happen many turns later under sustained reply
        load.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "stream": True,
            "cache_prompt": True,
            "options": {"num_ctx": 4096},
            "think": thinking,
        }

        try:
            with requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=timeout_sec,
                stream=True,
            ) as resp:
                resp.raise_for_status()

                full_response: List[str] = []
                for line in resp.iter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            if "message" in data and isinstance(data["message"], dict):
                                content = data["message"].get("content", "")
                                if content:
                                    full_response.append(content)
                                    if on_token:
                                        on_token(content)
                        except json.JSONDecodeError:
                            continue

                result = "".join(full_response)
                return result if result.strip() else None

        except requests.exceptions.Timeout:
            return None
        except Exception:
            return None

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
        # ``on_token`` is accepted for interface parity but not yet honoured
        # here: Ollama streams JSON-lines rather than SSE, so it needs its own
        # reassembly path. Buffering is a correct (if less lively) fallback —
        # the returned value is the same either way, which is what the
        # contract guarantees. Progressive display matters most on the cloud
        # path, where round-trip latency is highest.
        if on_token is not None:
            debug_log("OllamaBackend.chat: streaming not implemented, buffering", "llm")
        """Send an arbitrary messages array to Ollama and return the
        raw response JSON. Caller is responsible for interpreting
        assistant content (including JSON / tool calls).

        Main agentic chat uses ``num_ctx=CHAT_NUM_CTX`` so the system prompt
        (tool list + protocol guidance + memory context) does not
        overflow and force Ollama to truncate the tool schema — small
        models like ``gemma4:e2b`` then fall back to pre-trained
        ``tool_code`` scaffolding instead of producing valid tool calls.
        """
        sanitised = strip_nonstandard_message_fields(messages)
        payload: Dict[str, Any] = {
            "model": chat_model,
            "messages": sanitised,
            "stream": False,
            "cache_prompt": True,
            "options": {"num_ctx": CHAT_NUM_CTX},
        }
        # A request carrying tools never says ``think: false``. gemma4:e2b
        # has a thinking mode, and an explicit false that switches it off
        # also stops its native tool calls: with the persona prompt, 0/20
        # calls with the flag against 16/20 with the key absent, across
        # ``remember`` and ``getWeather`` (llm.spec.md has the run). Left
        # out, the key lets the model think at its own default.
        #
        # Only tool-carrying requests drop it. On tool-free calls the flag
        # earns its place: the same model extracts nothing at all from a
        # summary once it is free to ramble, so the knowledge extractor
        # fell from 5/5 to 3/5 eval cases when this was applied blanket.
        # Callers can still force the flag either way via ``extra_options``.
        if thinking or not tools:
            payload["think"] = thinking
        # ``extra_options`` keys land at the Ollama wire root for known
        # request-level fields (``keep_alive``, ``format``, ``think``, ``cache_prompt``);
        # the rest fold into the sampling-options dict. The split lets callers
        # pin per-request keep-alive without learning Ollama's wire shape.
        if extra_options and isinstance(extra_options, dict):
            for key, value in extra_options.items():
                if key in {"keep_alive", "format", "think", "cache_prompt"}:
                    payload[key] = value
                elif key == "options" and isinstance(value, dict):
                    payload["options"].update(value)
                elif key == "max_tokens":
                    # Ollama spells the generation cap ``num_predict``.
                    payload["options"]["num_predict"] = value
                else:
                    payload["options"][key] = value

        if tools and isinstance(tools, list) and len(tools) > 0:
            payload["tools"] = tools

        try:
            with requests.post(
                f"{self._base_url}/api/chat", json=payload, timeout=timeout_sec
            ) as resp:
                resp.raise_for_status()
                data = resp.json()
            if isinstance(data, dict):
                return data
        except requests.exceptions.Timeout:
            print("  ⏱️ LLM request timed out", flush=True)
            return None
        except requests.exceptions.ConnectionError:
            # Bubble out so callers (e.g. the intent judge) can distinguish
            # "server unreachable" from a transient error and apply their own
            # back-off policy.
            print("  ❌ LLM connection error", flush=True)
            raise
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 400 and tools:
                raise ToolsNotSupportedError(
                    f"Model {chat_model!r} returned HTTP 400 — native tools API not supported"
                )
            status = e.response.status_code if e.response is not None else "?"
            print(f"  ❌ LLM HTTP error (status {status})", flush=True)
            return None
        except Exception as e:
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
        """Embed ``text`` via Ollama's ``/api/embeddings``."""
        try:
            resp = requests.post(
                f"{self._base_url}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            vec = data.get("embedding")
            if isinstance(vec, list):
                return [float(x) for x in vec]
        except Exception:
            return None
        return None

    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        """List installed Ollama models via ``GET /api/tags``."""
        try:
            resp = requests.get(f"{self._base_url}/api/tags", timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", []) if isinstance(data, dict) else []
            names: List[str] = []
            for m in models:
                if isinstance(m, dict):
                    name = m.get("name")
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
        """Load ``model`` into resident memory for the requested
        ``keep_alive`` duration.

        Without ``prompt``: a minimal ``/api/generate`` request with an
        empty prompt, which loads the model and computes nothing.

        With ``prompt`` (``system``, ``user``): the ``/api/chat`` request a
        :meth:`direct` call with its default options sends for them, asking
        for one token. Ollama loads the model with the same options, runs
        it once and keeps the prompt computed, so a later ``direct`` call
        that opens with the same text reads only what follows.

        Best-effort: errors are swallowed so callers never crash on warmup
        failure."""
        if not self._base_url or not model:
            return False
        if prompt is not None:
            system_prompt, user_content = prompt
            url = f"{self._base_url}/api/chat"
            payload = self._direct_payload(model, system_prompt, user_content, max_tokens=1)
        else:
            url = f"{self._base_url}/api/generate"
            payload = {
                "model": model,
                "prompt": "",
                "stream": False,
                "options": {"num_predict": 1},
            }
        payload["keep_alive"] = keep_alive
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
            return resp.status_code == 200
        except Exception as e:
            debug_log(f"OllamaBackend.warm_up: {type(e).__name__} (model={model})", "llm")
            return False
