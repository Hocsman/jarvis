"""The settings' repr carries no secret.

A failing assertion on a call that took the settings prints them whole, and
so does a debug line that formats them: pytest shows the arguments of a mock
call it compared, an f-string shows the object. The repr of ``Settings`` is
what lands in the terminal or the log, so the fields that are credentials stay
out of it: the provider keys, the Brave key, the agenda address (whoever holds
it reads the calendar, ``read_agenda.spec.md``) and the MCP servers, whose
``env`` and ``headers`` blocks carry their tokens.

The eval suite's ``MockConfig`` stands in for the settings and reads the real
key from the environment, so it is held to the same.

Every value here is invented.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

from jarvis.config import Settings, load_settings

_EVALS = Path(__file__).resolve().parent.parent / "evals"


LLM_KEY = "sk-invented-llm-7f3a9c2e5b1d"
EMBEDDING_KEY = "sk-invented-embed-4c8e1a6f0b2d"
BRAVE_KEY = "BSA-invented-brave-9e2b7d4c1a"
AGENDA_ADDRESS = "https://calendar.example.invalid/private-5d1e8a3f/basic.ics"
MCP_ENV_TOKEN = "ghp-invented-mcp-env-2a6c9e0f4b"
MCP_HEADER_TOKEN = "Bearer invented-mcp-header-8b3d5f1a7c"

SECRETS = (
    LLM_KEY, EMBEDDING_KEY, BRAVE_KEY, AGENDA_ADDRESS,
    MCP_ENV_TOKEN, MCP_HEADER_TOKEN,
)

CHAT_MODEL = "invented-chat-model:3b"


@pytest.fixture
def settings_with_secrets(tmp_path, monkeypatch) -> Settings:
    """Settings loaded the way the app loads them, from a config file that
    holds a value in every secret field."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "llm_provider": "openai_compatible",
        "llm_base_url": "https://llm.example.invalid/v1",
        "llm_api_key": LLM_KEY,
        "llm_chat_model": CHAT_MODEL,
        "embedding_provider": "openai_compatible",
        "embedding_base_url": "https://embed.example.invalid/v1",
        "embedding_api_key": EMBEDDING_KEY,
        "brave_search_api_key": BRAVE_KEY,
        "agenda_source": AGENDA_ADDRESS,
        "mcps": {
            "invented-notes": {
                "transport": "stdio",
                "command": "invented-notes-server",
                "env": {"INVENTED_NOTES_TOKEN": MCP_ENV_TOKEN},
            },
            "invented-wiki": {
                "transport": "http",
                "url": "https://wiki.example.invalid/mcp",
                "headers": {"Authorization": MCP_HEADER_TOKEN},
            },
        },
    }), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    settings = load_settings()
    # The loader kept every secret: a test that finds none in the repr has
    # to be one where they were there to find.
    assert settings.llm_api_key == LLM_KEY
    assert settings.embedding_api_key == EMBEDDING_KEY
    assert settings.brave_search_api_key == BRAVE_KEY
    assert settings.agenda_source == AGENDA_ADDRESS
    assert settings.mcps["invented-notes"]["env"]["INVENTED_NOTES_TOKEN"] == MCP_ENV_TOKEN
    assert settings.mcps["invented-wiki"]["headers"]["Authorization"] == MCP_HEADER_TOKEN
    return settings


@pytest.mark.unit
@pytest.mark.parametrize("show", [repr, str], ids=["repr", "str"])
def test_no_secret_appears_when_the_settings_are_shown(settings_with_secrets, show):
    shown = show(settings_with_secrets)
    for secret in SECRETS:
        assert secret not in shown
    # The rest of the settings still reads, so a failure stays debuggable.
    assert f"llm_chat_model='{CHAT_MODEL}'" in shown
    assert "llm_provider='openai_compatible'" in shown


@pytest.mark.unit
def test_no_secret_appears_in_a_failed_comparison_of_a_call(settings_with_secrets):
    """The way it got out: pytest explaining a mock call that did not match."""
    from unittest.mock import Mock

    backend = Mock()
    backend(settings_with_secrets, "invented question")
    with pytest.raises(AssertionError) as failure:
        backend.assert_called_once_with(settings_with_secrets, "another question")
    for secret in SECRETS:
        assert secret not in str(failure.value)


@pytest.mark.unit
def test_the_secret_fields_still_decide_equality(settings_with_secrets):
    other_key = dataclasses.replace(settings_with_secrets, llm_api_key="sk-invented-other")
    assert other_key != settings_with_secrets
    same = dataclasses.replace(settings_with_secrets)
    assert same == settings_with_secrets


@pytest.mark.unit
def test_the_eval_stand_in_keeps_its_key_out_of_its_repr():
    if str(_EVALS) not in sys.path:
        sys.path.insert(0, str(_EVALS))
    from helpers import MockConfig

    cfg = MockConfig(llm_api_key=LLM_KEY, brave_search_api_key=BRAVE_KEY)
    shown = repr(cfg)
    assert LLM_KEY not in shown
    assert BRAVE_KEY not in shown
    assert "ollama_chat_model=" in shown
