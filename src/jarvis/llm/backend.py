"""Provider-agnostic LLM backend interface.

Every supported LLM runtime (Ollama, OpenAI-compatible servers like
LM Studio / oMLX, and Anthropic's Messages API) implements this ABC. Callers obtain an instance via
``jarvis.llm.get_llm_backend(settings)`` and never construct backends
directly so the chosen runtime can swap based on user config.

The method signatures intentionally mirror the function-style helpers
(``call_llm_direct``, ``call_llm_streaming``, ``chat_with_messages``)
so the two styles are interchangeable: each helper takes ``base_url``
plus the same args and forwards to the matching backend method.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# Fields allowed per message ``role`` in the OpenAI Chat Completions schema.
# Any field outside this set (e.g. engine-internal annotations like
# ``tool_name``, ``tool_failed``, ``_is_context_injected``, ``_cache_marks``) MUST be
# stripped before the message reaches the wire, because strict servers
# (llama.cpp, vLLM, etc.) reject unknown fields with 400 or 422.
_ALLOWED_FIELDS_BY_ROLE: Dict[str, set[str]] = {
    "system": {"role", "content", "name"},
    "user": {"role", "content", "name"},
    "assistant": {"role", "content", "tool_calls", "name", "reasoning_content"},
    "tool": {"role", "tool_call_id", "content"},
}


# Engine-internal annotation on a system message: the character offsets in
# its ``content`` where a part that stays the same from one call to the
# next ends (the reply engine's persona and profile, then the summary of
# the conversation's earlier part). A backend with a prefix cache that
# only reads back up to a breakpoint (Anthropic) breaks the cache there;
# the others strip it like every other annotation.
CACHE_MARKS = "_cache_marks"


# The context window a ``chat()`` call asks for where the provider has one
# to ask for (Ollama's ``num_ctx``). Ollama loads a model again for another
# context size, so a single-shot call that runs on the chat model between
# two of its turns and asks for another one costs that call the reload and
# the next chat call a second one. The tool-result digest and the planner
# ask for this one.
CHAT_NUM_CTX = 8192


def cache_marks(message: Dict[str, Any]) -> List[int]:
    """The usable marks of ``message``: whole offsets strictly inside its
    text, in order, each once. Anything else is ignored rather than
    trusted."""
    content = message.get("content")
    raw = message.get(CACHE_MARKS)
    if not isinstance(content, str) or not isinstance(raw, (list, tuple)):
        return []
    return sorted({
        mark for mark in raw
        if isinstance(mark, int) and not isinstance(mark, bool) and 0 < mark < len(content)
    })


def cut_at_marks(text: str, marks: List[int]) -> List[str]:
    """``text`` in the pieces ``marks`` (as :func:`cache_marks` returns
    them) separate; joined, they are ``text``."""
    bounds = [0, *marks, len(text)]
    return [text[start:end] for start, end in zip(bounds, bounds[1:])]


def strip_nonstandard_message_fields(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return a new list of messages with fields not in the OpenAI Chat
    Completions schema removed.

    The reply engine annotates some messages with internal fields it
    uses for the plan-step count and carry-over logic (``tool_name``,
    ``tool_failed`` on tool messages, ``_is_context_injected`` on
    system messages). These must be stripped before the payload is
    serialised because strict servers (e.g. llama.cpp, vLLM)
    reject unknown fields with a 400 or 422 error.

    Each message retains only the fields allowed for its ``role``;
    messages whose role is not in the known set are returned as-is
    so future roles (``developer``, ``function``) are not silently dropped.
    """
    allowed = _ALLOWED_FIELDS_BY_ROLE.get
    cleaned: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "")
        fields = allowed(role)
        if fields is not None:
            cleaned.append({k: v for k, v in msg.items() if k in fields})
        else:
            cleaned.append(dict(msg))
    return cleaned


class ToolsNotSupportedError(Exception):
    """Raised when a backend rejects the ``tools`` parameter.

    For Ollama this corresponds to the HTTP 400 the server returns when
    the loaded model does not declare native tool-calling support; the
    reply engine catches this and falls back to text-based tool calls
    in the same turn.
    """

    pass


class LLMBackend(ABC):
    """Common interface for the LLM runtimes Jarvis talks to.

    Implementations are responsible for translating the calls below
    into their native HTTP shape (Ollama ``/api/chat``, OpenAI
    ``/chat/completions``, Anthropic ``/v1/messages``) and for
    normalising responses into the formats described per-method.
    """

    @abstractmethod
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
        """Single-shot system+user prompt; returns the assistant text or
        ``None`` on timeout / error / empty response.

        ``images`` are JPEG files the user message is about, shown to the
        model ahead of it in the order given. A model that takes no pictures
        fails as any other call does, or answers that it sees none.

        ``max_tokens`` caps the generation. The classification-shaped callers
        (tool router, memory extractor, digests) have bounded output — a list
        of tool names, a small JSON object — but an uncapped model rambles
        well past it: measured 200-358 tokens for a ~35-token answer, and the
        wasted tokens are pure latency on a remote endpoint. Set it generously
        (2-3x the expected answer) so a slightly long reply is never truncated
        mid-JSON."""

    @abstractmethod
    def streaming(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        on_token: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 30.0,
        thinking: bool = False,
    ) -> Optional[str]:
        """Streaming variant; ``on_token`` is invoked once per chunk.
        Returns the concatenated full text, or ``None`` if no content
        was produced."""

    @abstractmethod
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
        """Arbitrary-messages chat. Returns the raw response dict so the
        caller (today: the reply engine) can inspect both content and
        ``tool_calls``. Raises :class:`ToolsNotSupportedError` when the
        model rejects the ``tools`` parameter so the caller can fall
        back to text-based tool calling without losing the turn.

        ``on_token``, when given, receives content deltas as the model
        generates them, so a UI can render the reply progressively. The
        return value must be identical whether or not it is supplied —
        streaming is an additional output channel, never a different
        result. Implementations that cannot stream must still accept the
        argument and may ignore it."""

    @abstractmethod
    def embed(
        self,
        text: str,
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[float]]:
        """Embed ``text`` with ``model``. Returns the float vector or
        ``None`` on error / unsupported. Backends without an embedding
        endpoint (e.g. some oMLX builds) may always return ``None`` —
        memory routing will then fall back per the embeddings config."""

    @abstractmethod
    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        """List the model names the runtime currently has loaded /
        available locally. Returns an empty list on error or when the
        runtime exposes no listing endpoint."""

    def warm_up(
        self,
        model: str,
        timeout_sec: float = 60.0,
        keep_alive: str = "30m",
        prompt: Optional[Tuple[str, str]] = None,
    ) -> bool:
        """Page ``model`` into the runtime's resident memory ahead of the
        first real request. Default implementation is a no-op suitable for
        runtimes without per-call model unloading (OpenAI-compatible servers
        keep models warm at server load time). Backends that benefit from
        explicit warmup (e.g. Ollama, which unloads after ``keep_alive``)
        override to perform the runtime-specific ping.

        ``prompt`` is a ``(system, user)`` pair a later :meth:`direct` call
        with its default options will open with. A runtime that keeps a
        computed prompt between requests computes it here, so that call
        reads only what follows; one that keeps nothing, or bills every
        token, does not send it."""
        return True
