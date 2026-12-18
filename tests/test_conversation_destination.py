"""Who receives the conversation off home, read from the settings alone.

The tray shows it so he never has to wonder whether what he says leaves
the machine. The answer is read the way the factory reads the endpoints
it sends to, so the line and the traffic cannot disagree, and it never
claims home for an address it cannot read.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jarvis.llm import ConversationDestination, conversation_destination


def _settings(**overrides):
    base = {
        "llm_provider": "ollama",
        "ollama_base_url": "http://127.0.0.1:11434",
        "llm_base_url": "",
        "embedding_provider": "",
        "embedding_base_url": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_the_anthropic_provider_is_named():
    where = conversation_destination(_settings(llm_provider="anthropic"))

    assert where.remote == ("Anthropic",)


def test_ollama_on_this_computer_stays_on_this_computer():
    where = conversation_destination(_settings())

    assert where == ConversationDestination(remote=(), on_this_computer=True)


def test_a_localhost_server_stays_on_this_computer():
    where = conversation_destination(_settings(
        llm_provider="openai_compatible", llm_base_url="http://localhost:1234/v1"))

    assert where == ConversationDestination(remote=(), on_this_computer=True)


def test_a_server_on_the_network_stays_home_but_not_on_this_computer():
    where = conversation_destination(_settings(
        llm_provider="openai_compatible", llm_base_url="http://192.168.1.20:1234/v1"))

    assert where == ConversationDestination(remote=(), on_this_computer=False)


def test_a_remote_openai_compatible_server_is_named_by_its_host():
    where = conversation_destination(_settings(
        llm_provider="openai_compatible", llm_base_url="https://api.example.org/v1"))

    assert where.remote == ("api.example.org",)


def test_an_ollama_at_a_public_address_is_where_the_words_go():
    """chat_is_remote counts the Ollama provider as home for routing; the
    question here is where the words travel, and they travel there."""
    where = conversation_destination(_settings(ollama_base_url="http://gpu.example.com:11434"))

    assert where.remote == ("gpu.example.com",)


def test_remote_embeddings_are_named_even_with_the_chat_at_home():
    where = conversation_destination(_settings(
        embedding_provider="openai_compatible",
        embedding_base_url="https://embed.example.net/v1"))

    assert where.remote == ("embed.example.net",)


def test_the_chat_comes_first_and_each_name_once():
    where = conversation_destination(_settings(
        llm_provider="openai_compatible", llm_base_url="https://api.example.org/v1",
        embedding_base_url="https://api.example.org/v1/embeddings",
        ollama_base_url="http://gpu.example.com:11434"))

    assert where.remote == ("api.example.org", "gpu.example.com")


def test_anthropic_embeds_on_ollama_so_a_remote_ollama_is_named_after_it():
    where = conversation_destination(_settings(
        llm_provider="anthropic", ollama_base_url="https://ollama.example.com"))

    assert where.remote == ("Anthropic", "ollama.example.com")


def test_an_address_with_no_host_is_never_home():
    where = conversation_destination(_settings(
        llm_provider="openai_compatible", llm_base_url="http://"))

    assert where.remote == ("an unreadable address",)


@pytest.mark.parametrize("provider, field, url", [
    ("openai_compatible", "llm_base_url", "http://evil.example\\@127.0.0.1:1234/v1"),
    ("openai_compatible", "llm_base_url", "http://evil.example\\.localhost:1234/v1"),
    ("openai_compatible", "llm_base_url", "http://[::ffff:1%393.184.216.34]:8080/v1"),
    ("ollama", "ollama_base_url", "http://evil.example\\@127.0.0.1:11434"),
])
def test_an_address_requests_reads_differently_is_unreadable(provider, field, url):
    """``urllib.parse`` reads a home address in each; ``requests`` sends
    the words elsewhere. The line names neither home nor the host it
    cannot trust."""
    where = conversation_destination(_settings(llm_provider=provider, **{field: url}))

    assert where.remote == ("an unreadable address",)
    assert where.on_this_computer is False


def test_an_ollama_address_saved_with_a_trailing_newline_is_still_home(tmp_path, monkeypatch):
    """Trailing whitespace is part of a URL for ``requests``; the settings
    drop it, as they do for the other addresses, rather than show home as
    an unreadable address."""
    import json

    from jarvis.config import load_settings

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"ollama_base_url": "http://127.0.0.1:11434\n"}), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    where = conversation_destination(load_settings())

    assert where == ConversationDestination(remote=(), on_this_computer=True)


def test_credentials_and_ports_are_not_part_of_the_name():
    """The name lands in a menu and a tooltip; a key written into the URL
    must not."""
    where = conversation_destination(_settings(
        llm_provider="openai_compatible",
        llm_base_url="https://user:s3cr3t@api.example.org:8443/v1"))

    assert where.remote == ("api.example.org",)
    assert not any("s3cr3t" in name or "8443" in name for name in where.remote)


@pytest.mark.parametrize("url, on_this_computer", [
    ("http://[::1]:1234/v1", True),
    ("http://lm.localhost:1234/v1", True),
    ("http://127.0.1.1:1234/v1", True),
    ("http://box.local:1234/v1", False),
])
def test_where_home_is(url, on_this_computer):
    where = conversation_destination(_settings(llm_provider="openai_compatible", llm_base_url=url))

    assert where == ConversationDestination(remote=(), on_this_computer=on_this_computer)


@pytest.mark.parametrize("url", [
    "http://[bad",
    "localhost:1234",
    "ftp://files.example.org",
    "sk-or-v1-0123456789abcdef",
])
def test_what_is_not_an_http_address_is_unreadable(url):
    """The backends send nothing to a URL without http or https, and a key
    pasted into the URL field must never be shown as a host."""
    where = conversation_destination(_settings(llm_provider="openai_compatible", llm_base_url=url))

    assert where.remote == ("an unreadable address",)


@pytest.mark.parametrize("provider", ["ollama", "openai_compatible", "anthropic"])
def test_nothing_is_asked_of_the_network(provider, monkeypatch):
    import socket

    def no_network(*_args, **_kwargs):
        raise AssertionError("the network was asked")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)

    conversation_destination(_settings(
        llm_provider=provider, llm_base_url="https://api.example.org/v1"))
