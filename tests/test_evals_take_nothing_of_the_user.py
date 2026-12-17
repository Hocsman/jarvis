"""The evals that run the real chat model take the user's settings without
the user.

``real_model_config`` (``evals/conftest.py``) hands those evals
``settings_without_the_user`` (``evals/helpers.py``): the provider, the
models and the keys stay, and every field that describes the user or
points at their data is blanked. An eval that offers every tool could
otherwise read the user's repositories through ``projectActivity``, their
calendar through ``readAgenda`` or their files through an MCP server, and
send what it read to the provider along with the turn.

Every field of ``Settings`` is either kept or blanked, by name. A field
added to ``Settings`` is neither until someone decides which, and until
then no eval runs on the real settings: the new field could be the next
one that describes the user.

Every value below is invented.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from evals.helpers import KEPT_FROM_THE_USER, settings_without_the_user


def _load(monkeypatch, tmp_path: Path, config: dict):
    """``load_settings`` on a config file of the test's own."""
    from jarvis.config import load_settings

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
    return load_settings()


def _everything(settings) -> str:
    """Every value the settings carry, as one string to search."""
    return repr([getattr(settings, f.name) for f in dataclasses.fields(settings)])


def _an_invented_life(home: Path) -> dict:
    """The settings of an invented user: a value for each field that says
    who they are, where they are, or where their data lives."""
    return {
        "db_path": str(home / "donnees" / "jarvis.db"),
        "weather_city": "Port-Ondine",
        "whisper_vocabulary": ["Maelys Quervran", "Port-Ondine"],
        "dictation_custom_dictionary": ["Quervran", "Ondinexa"],
        "agenda_source": "https://calendrier.example.invalid/prive/7f3a9c/basic.ics",
        "claude_code_projects_dir": str(home / "Projets"),
        "mcps": {
            "fichiers": {
                "command": "serveur-de-fichiers-invente",
                "args": [str(home / "Documents")],
            },
        },
        "face_portrait_path": str(home / "portrait.png"),
        "tts_chatterbox_audio_prompt": str(home / "voix.wav"),
        "tts_kyutai_voice": str(home / "voix-clonee.safetensors"),
        "location_enabled": True,
        "location_auto_detect": True,
        "location_ip_address": "203.0.113.42",
        "location_cgnat_resolve_public_ip": True,
    }


# What the invented life leaves in the settings it is loaded into.
_TRACES = (
    "maison-inventee",
    "Port-Ondine",
    "Quervran",
    "Ondinexa",
    "calendrier.example.invalid",
    "serveur-de-fichiers-invente",
    "203.0.113.42",
)


@pytest.mark.unit
def test_nothing_that_describes_the_user_reaches_an_eval(monkeypatch, tmp_path):
    settings = _load(monkeypatch, tmp_path, _an_invented_life(tmp_path / "maison-inventee"))
    sandbox = tmp_path / "bac-a-sable"

    evaluated = settings_without_the_user(settings, sandbox)

    loaded = _everything(settings)
    assert all(trace in loaded for trace in _TRACES), (
        "the loader dropped part of the invented life, so the test proves nothing"
    )
    left = [trace for trace in _TRACES if trace in _everything(evaluated)]
    assert not left, f"an eval would still see {left}"
    assert sandbox in Path(evaluated.db_path).parents, evaluated.db_path
    assert evaluated.location_enabled is False
    assert evaluated.location_auto_detect is False
    # The weather tool looks the place up without asking whether location
    # is on: behind a carrier's shared address it would ask OpenDNS for the
    # public one, and find the city from there.
    assert evaluated.location_cgnat_resolve_public_ip is False


@pytest.mark.unit
def test_the_provider_the_models_and_the_keys_stay(monkeypatch, tmp_path):
    monkeypatch.setenv("CLE_INVENTEE_POUR_LE_TEST", "sk-ant-cle-inventee-0000")
    settings = _load(monkeypatch, tmp_path, {
        "llm_provider": "anthropic",
        "llm_api_key_env": "CLE_INVENTEE_POUR_LE_TEST",
        "llm_chat_model": "claude-modele-invente",
        "intent_judge_model": "claude-juge-invente",
        "tool_router_model": "claude-routeur-invente",
        "brave_search_api_key": "cle-brave-inventee",
    })

    evaluated = settings_without_the_user(settings, tmp_path / "bac-a-sable")

    assert evaluated.llm_provider == "anthropic"
    assert evaluated.llm_api_key == "sk-ant-cle-inventee-0000"
    assert evaluated.llm_chat_model == "claude-modele-invente"
    assert evaluated.intent_judge_model == "claude-juge-invente"
    assert evaluated.tool_router_model == "claude-routeur-invente"
    assert evaluated.brave_search_api_key == "cle-brave-inventee"
    changed = [name for name in KEPT_FROM_THE_USER
               if getattr(evaluated, name) != getattr(settings, name)]
    assert not changed, f"kept from the user's settings, yet changed: {changed}"


@pytest.mark.unit
def test_every_setting_is_kept_or_blanked(monkeypatch, tmp_path):
    """The settings as they stand pass: each field has been decided."""
    settings = _load(monkeypatch, tmp_path, {})

    settings_without_the_user(settings, tmp_path / "bac-a-sable")


@pytest.mark.unit
def test_a_setting_nobody_decided_on_stops_the_evals(monkeypatch, tmp_path):
    from jarvis.config import Settings

    @dataclasses.dataclass(frozen=True)
    class WithOneMore(Settings):
        favourite_bakery: str

    settings = _load(monkeypatch, tmp_path, {})
    values = {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings)}
    newer = WithOneMore(**values, favourite_bakery="Boulangerie Inventee")

    with pytest.raises(RuntimeError, match="favourite_bakery"):
        settings_without_the_user(newer, tmp_path / "bac-a-sable")


@pytest.mark.unit
def test_a_name_settings_no_longer_has_stops_the_evals(monkeypatch, tmp_path):
    """The lists name the fields as they are, so they read as the record of
    what an eval takes from the user."""
    settings = _load(monkeypatch, tmp_path, {})
    gone = "brave_search_api_key"
    fewer = dataclasses.make_dataclass(
        "WithOneLess",
        [(f.name, f.type) for f in dataclasses.fields(settings) if f.name != gone],
        frozen=True,
    )
    older = fewer(**{f.name: getattr(settings, f.name)
                     for f in dataclasses.fields(settings) if f.name != gone})

    with pytest.raises(RuntimeError, match=gone):
        settings_without_the_user(older, tmp_path / "bac-a-sable")
