"""Redaction decorator for cloud-bound LLM backends.

When chat runs against a remote provider (OpenAI-compatible endpoints
like OpenRouter, Mistral, OpenAI, or Anthropic), the prompt leaves the
machine. The
project's privacy contract — the same automatic scrub that protects
on-disk diary writes — should apply before any byte crosses the wire.

``RedactingBackend`` wraps any :class:`LLMBackend` and scrubs the text
arguments on the egress methods (``direct``, ``streaming``, ``chat``,
``embed``) via :func:`jarvis.utils.redact.scrub_secrets` before
delegating to the inner backend. ``list_models`` carries no user
content and passes straight through; the prompt a ``warm_up`` may carry
is the opening of a later ``direct`` call and is scrubbed as that call
is.

Design choice — decorator, not a constructor flag on the concrete
backend: this keeps the upstream ``OpenAICompatibleBackend`` untouched
(minimal divergence from upstream) and makes redaction a composable
layer the factory can add or drop with one ``if``. It is itself a
first-class ``LLMBackend`` so callers never branch on whether redaction
is active.

``scrub_secrets`` (not ``redact``) is used because it preserves
newlines and applies no length cap — system prompts and multi-turn
message arrays must keep their structure; only the secret-shaped tokens
(emails, API keys, JWTs, password/token/secret keyword pairs) are
masked. A picture is not text: whatever is written in it goes through.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .backend import CACHE_MARKS, LLMBackend, cache_marks, cut_at_marks
from ..debug import debug_log
from ..utils.redact import scrub_secrets


def _scrub(text: Any) -> Any:
    """Scrub a value when it's a non-empty string; pass anything else
    through unchanged (structured content blocks, None, etc.)."""
    if isinstance(text, str) and text:
        return scrub_secrets(text)
    return text


def _scrub_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a shallow copy of ``messages`` with every string
    ``content`` field scrubbed. Tool-call metadata and non-string
    content (e.g. multimodal blocks) are left untouched.

    Scrubbing shortens or lengthens the text, so the cache marks of a
    message (``CACHE_MARKS``) are recomputed: each marked piece is
    scrubbed on its own and the marks moved to the new piece ends. When
    that does not give exactly the whole text scrubbed at once (a secret
    cut by a mark), the whole text is what goes and the marks are dropped:
    the cache may miss, the scrub never does."""
    out: List[Dict[str, Any]] = []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            scrubbed = dict(m)
            scrubbed["content"] = scrub_secrets(m["content"])
            if CACHE_MARKS in m:
                pieces = [scrub_secrets(p) for p in cut_at_marks(m["content"], cache_marks(m))]
                if "".join(pieces) == scrubbed["content"]:
                    scrubbed[CACHE_MARKS] = list(accumulate(len(p) for p in pieces[:-1]))
                else:
                    del scrubbed[CACHE_MARKS]
                    debug_log("redaction: a secret straddles a cache mark, marks dropped", "llm")
            out.append(scrubbed)
        else:
            out.append(m)
    return out


class RedactingBackend(LLMBackend):
    """Wrap an ``LLMBackend`` and scrub user/system text before it is
    sent to the inner (cloud) backend."""

    def __init__(self, inner: LLMBackend) -> None:
        self._inner = inner

    @property
    def inner(self) -> LLMBackend:
        return self._inner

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
        return self._inner.direct(
            chat_model,
            _scrub(system_prompt),
            _scrub(user_content),
            timeout_sec=timeout_sec,
            thinking=thinking,
            num_ctx=num_ctx,
            temperature=temperature,
            max_tokens=max_tokens,
            images=images,
        )

    def streaming(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        on_token: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 30.0,
        thinking: bool = False,
    ) -> Optional[str]:
        return self._inner.streaming(
            chat_model,
            _scrub(system_prompt),
            _scrub(user_content),
            on_token=on_token,
            timeout_sec=timeout_sec,
            thinking=thinking,
        )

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
        # ``on_token`` carries model output, not user input, so it needs no
        # scrubbing — redaction guards what leaves the machine. It is passed
        # through so streaming survives the decorator.
        return self._inner.chat(
            chat_model,
            _scrub_messages(messages),
            timeout_sec=timeout_sec,
            extra_options=extra_options,
            tools=tools,
            thinking=thinking,
            on_token=on_token,
        )

    def embed(
        self,
        text: str,
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[float]]:
        # Embedding text egresses too when embeddings run in the cloud.
        return self._inner.embed(_scrub(text), model, timeout_sec=timeout_sec)

    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        return self._inner.list_models(timeout_sec=timeout_sec)

    def warm_up(
        self,
        model: str,
        timeout_sec: float = 60.0,
        keep_alive: str = "30m",
        prompt: Optional[Tuple[str, str]] = None,
    ) -> bool:
        # Scrubbed as ``direct`` scrubs it: the prompt is the opening of a
        # later ``direct`` call, and the two have to be the same text.
        if prompt is not None:
            prompt = (_scrub(prompt[0]), _scrub(prompt[1]))
        return self._inner.warm_up(
            model, timeout_sec=timeout_sec, keep_alive=keep_alive, prompt=prompt,
        )
