"""Tests for the RedactingBackend decorator + factory wiring.

The decorator scrubs secret-shaped tokens from prompts before they
reach the inner (cloud) backend. The factory wraps the
OpenAI-compatible backend with it when ``auto_redact_before_cloud``
is set (the default), and never wraps the local Ollama backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pytest

from jarvis.llm.backend import LLMBackend
from jarvis.llm.redacting import RedactingBackend


class _SpyBackend(LLMBackend):
    """Records the arguments it was called with so tests can assert
    the text was scrubbed before delegation."""

    def __init__(self) -> None:
        self.calls: Dict[str, Any] = {}

    def direct(self, chat_model, system_prompt, user_content, timeout_sec=10.0,
               thinking=False, num_ctx=4096, temperature=None, max_tokens=None, images=()):
        self.calls["direct"] = {"system": system_prompt, "user": user_content, "images": images}
        return "ok"

    def streaming(self, chat_model, system_prompt, user_content, on_token=None,
                  timeout_sec=30.0, thinking=False):
        self.calls["streaming"] = {"system": system_prompt, "user": user_content}
        return "ok"

    def chat(self, chat_model, messages, timeout_sec=30.0, extra_options=None,
             tools=None, thinking=False, on_token=None):
        self.calls["chat"] = {"messages": messages}
        return {"message": {"role": "assistant", "content": "ok"}}

    def embed(self, text, model, timeout_sec=15.0):
        self.calls["embed"] = {"text": text}
        return [0.0]

    def list_models(self, timeout_sec=5.0):
        self.calls["list_models"] = True
        return ["m"]


# A user prompt carrying secret-shaped tokens the scrub must mask.
_DIRTY = "email me at alice@example.com, my AWS key is AKIAIOSFODNN7EXAMPLE"


class TestRedactingBackendScrubs:

    @pytest.mark.unit
    def test_direct_scrubs_system_and_user(self) -> None:
        spy = _SpyBackend()
        RedactingBackend(spy).direct("m", _DIRTY, _DIRTY)
        sent = spy.calls["direct"]
        assert "alice@example.com" not in sent["user"]
        assert "AKIAIOSFODNN7EXAMPLE" not in sent["user"]
        assert "alice@example.com" not in sent["system"]

    @pytest.mark.unit
    def test_a_photo_goes_through_as_it_was_taken(self) -> None:
        """There is no text in it to scrub, and the words beside it are."""
        spy = _SpyBackend()
        photo = b"\xff\xd8" + _DIRTY.encode()

        RedactingBackend(spy).direct("m", "sys", _DIRTY, images=[photo])

        assert list(spy.calls["direct"]["images"]) == [photo]
        assert "alice@example.com" not in spy.calls["direct"]["user"]

    @pytest.mark.unit
    def test_streaming_scrubs(self) -> None:
        spy = _SpyBackend()
        RedactingBackend(spy).streaming("m", "sys", _DIRTY)
        assert "alice@example.com" not in spy.calls["streaming"]["user"]

    @pytest.mark.unit
    def test_chat_scrubs_each_message(self) -> None:
        spy = _SpyBackend()
        msgs = [
            {"role": "system", "content": "you are a butler"},
            {"role": "user", "content": _DIRTY},
        ]
        RedactingBackend(spy).chat("m", msgs)
        sent = spy.calls["chat"]["messages"]
        assert "alice@example.com" not in sent[1]["content"]
        # Original list must not be mutated in place.
        assert "alice@example.com" in msgs[1]["content"]

    @pytest.mark.unit
    def test_marks_still_end_the_lasting_part_once_it_is_scrubbed(self) -> None:
        """The reply engine marks where the part of its system message that
        lasts from reply to reply ends (``_cache_marks``). Scrubbing an
        address out of that part shortens it; the mark must follow, or the
        cache would break inside the part that changes."""
        from jarvis.utils.redact import scrub_secrets

        spy = _SpyBackend()
        head = "Profile: writes to theo.marchand@example.org about bikes."
        turn = "\n\n[Context: 21:14]"
        RedactingBackend(spy).chat("m", [
            {"role": "system", "content": head + turn, "_cache_marks": [len(head)]},
            {"role": "user", "content": "hello"},
        ])

        sent = spy.calls["chat"]["messages"][0]
        mark = sent["_cache_marks"][0]
        assert sent["content"][:mark] == scrub_secrets(head)
        assert sent["content"][mark:] == turn
        assert "theo.marchand@example.org" not in sent["content"]

    @pytest.mark.unit
    def test_a_secret_cut_by_a_mark_is_scrubbed_whole(self) -> None:
        """Scrubbing the parts one by one must never let through what
        scrubbing the whole message catches: when the two disagree, the
        whole message is scrubbed and the marks are dropped."""
        from jarvis.utils.redact import scrub_secrets

        spy = _SpyBackend()
        content = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----"
        RedactingBackend(spy).chat("m", [
            {"role": "system", "content": content, "_cache_marks": [content.index("\n")]},
        ])

        sent = spy.calls["chat"]["messages"][0]
        assert sent["content"] == scrub_secrets(content)
        assert "MIIabc" not in sent["content"]
        assert not sent.get("_cache_marks")

    @pytest.mark.unit
    def test_chat_preserves_non_string_content(self) -> None:
        """Multimodal / structured content blocks pass through untouched."""
        spy = _SpyBackend()
        block = [{"type": "image", "data": "..."}]
        msgs = [{"role": "user", "content": block}]
        RedactingBackend(spy).chat("m", msgs)
        assert spy.calls["chat"]["messages"][0]["content"] is block

    @pytest.mark.unit
    def test_embed_scrubs(self) -> None:
        spy = _SpyBackend()
        RedactingBackend(spy).embed(_DIRTY, "embed-model")
        assert "alice@example.com" not in spy.calls["embed"]["text"]

    @pytest.mark.unit
    def test_list_models_passthrough(self) -> None:
        spy = _SpyBackend()
        assert RedactingBackend(spy).list_models() == ["m"]

    @pytest.mark.unit
    def test_a_warm_up_prompt_is_scrubbed_as_direct_scrubs_it(self) -> None:
        """A warm-up prompt is the opening of a later ``direct`` call, so it
        leaves scrubbed, and scrubbed the same way, or the two differ."""
        warmed: Dict[str, Any] = {}

        class _WarmSpy(_SpyBackend):
            def warm_up(self, model, timeout_sec=60.0, keep_alive="30m", prompt=None):
                warmed.update(model=model, keep_alive=keep_alive, prompt=prompt)
                return True

        spy = _WarmSpy()
        backend = RedactingBackend(spy)
        backend.direct("m", _DIRTY, _DIRTY)

        assert backend.warm_up("m", keep_alive="1m", prompt=(_DIRTY, _DIRTY)) is True
        assert warmed["prompt"] == (spy.calls["direct"]["system"], spy.calls["direct"]["user"])
        assert warmed["keep_alive"] == "1m"


# ── Factory wiring ──────────────────────────────────────────────────────


@dataclass
class _Cfg:
    llm_provider: str = "openai_compatible"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = "sk-or-test"
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_provider: str = "ollama"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    auto_redact_before_cloud: bool = True


class TestFactoryRedactionWiring:

    @pytest.mark.unit
    def test_openai_compatible_wrapped_when_flag_on(self) -> None:
        from jarvis.llm.factory import get_llm_backend
        backend = get_llm_backend(_Cfg(auto_redact_before_cloud=True))
        assert isinstance(backend, RedactingBackend), (
            "openai_compatible chat backend must be wrapped in "
            "RedactingBackend when auto_redact_before_cloud is on"
        )

    @pytest.mark.unit
    def test_openai_compatible_not_wrapped_when_flag_off(self) -> None:
        from jarvis.llm.factory import get_llm_backend
        from jarvis.llm.openai_compatible import OpenAICompatibleBackend
        backend = get_llm_backend(_Cfg(auto_redact_before_cloud=False))
        assert isinstance(backend, OpenAICompatibleBackend)
        assert not isinstance(backend, RedactingBackend)

    @pytest.mark.unit
    def test_ollama_never_wrapped(self) -> None:
        """Local Ollama prompts never leave the machine — no redaction
        overhead even when the flag is on."""
        from jarvis.llm.factory import get_llm_backend
        from jarvis.llm.ollama import OllamaBackend
        cfg = _Cfg(llm_provider="ollama", auto_redact_before_cloud=True)
        backend = get_llm_backend(cfg)
        assert isinstance(backend, OllamaBackend)
        assert not isinstance(backend, RedactingBackend)

    @pytest.mark.unit
    def test_local_embedding_not_wrapped(self) -> None:
        """Embeddings pinned to Ollama (our default for the cloud-chat
        setup) stay local and unwrapped even with redaction on."""
        from jarvis.llm.factory import get_embedding_backend
        from jarvis.llm.ollama import OllamaBackend
        cfg = _Cfg(embedding_provider="ollama", auto_redact_before_cloud=True)
        backend = get_embedding_backend(cfg)
        assert isinstance(backend, OllamaBackend)
