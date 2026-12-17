"""Whether the judge model can be reached, asked of the provider the evals
run on.

Every ``@requires_judge_llm`` eval is skipped when the check says no, and
a skip fails nothing: a wrong "no" quietly takes cases out of a run. So
the check asks the provider the suite is pointed at, through the backend
``call_judge_llm`` uses, and when the answer is no it says what is
missing rather than only that something is.

Every key and model name below is invented.
"""

from __future__ import annotations

import pytest

from evals import helpers

_KEY_VAR = "CLE_INVENTEE_DU_JUGE"
_KEY = "sk-ant-cle-inventee-0000"
_MODEL = "claude-juge-invente-1"


class _Provider:
    """A backend that lists models and records who asked."""

    def __init__(self, models):
        self.models = list(models)
        self.asked_with = []

    def list_models(self, timeout_sec: float = 5.0):
        return list(self.models)


@pytest.fixture
def no_http(monkeypatch):
    """Anthropic refuses the Bearer header an OpenAI-style ``/models``
    probe sends, so the check asks through the backend: nothing here goes
    through ``requests``."""
    import requests

    def refused(*args, **kwargs):
        raise AssertionError(f"the check sent an HTTP request: {args!r}")

    monkeypatch.setattr(requests, "get", refused)


@pytest.fixture
def on_anthropic(monkeypatch, no_http):
    monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(helpers, "EVAL_LLM_BASE_URL", "")
    monkeypatch.setattr(helpers, "EVAL_LLM_API_KEY_ENV", _KEY_VAR)
    monkeypatch.setenv(_KEY_VAR, _KEY)
    monkeypatch.setattr(helpers, "JUDGE_MODEL", _MODEL)


@pytest.fixture
def anthropic_lists(monkeypatch):
    """Stand the backend factory in, with the models the provider lists."""
    import jarvis.llm

    def install(models):
        provider = _Provider(models)

        def factory(settings, model=None):
            provider.asked_with.append(settings)
            return provider

        monkeypatch.setattr(jarvis.llm, "get_llm_backend", factory)
        return provider

    return install


@pytest.mark.unit
class TestOnAnthropic:

    def test_a_model_it_serves_is_available(self, on_anthropic, anthropic_lists):
        provider = anthropic_lists(["claude-autre-modele", _MODEL])

        assert helpers.judge_llm_unavailable_reason() is None
        asked = provider.asked_with[-1]
        assert asked.llm_provider == "anthropic"
        assert asked.llm_api_key == _KEY

    def test_a_dated_model_answers_to_its_name_without_the_date(
        self, on_anthropic, anthropic_lists,
    ):
        anthropic_lists([f"{_MODEL}-20260101"])

        assert helpers.judge_llm_unavailable_reason() is None

    def test_an_ollama_tag_as_the_judge_says_which_variable_to_set(
        self, on_anthropic, anthropic_lists, monkeypatch,
    ):
        provider = anthropic_lists([_MODEL])
        monkeypatch.setattr(helpers, "JUDGE_MODEL", "modele-local-invente:2b")

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None
        assert "EVAL_JUDGE_MODEL" in reason
        assert "modele-local-invente:2b" in reason
        assert provider.asked_with == [], "a tag Anthropic cannot serve needs no request"

    def test_no_variable_named_for_the_key_says_so(
        self, on_anthropic, anthropic_lists, monkeypatch,
    ):
        anthropic_lists([_MODEL])
        monkeypatch.setattr(helpers, "EVAL_LLM_API_KEY_ENV", "")

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and "EVAL_LLM_API_KEY_ENV" in reason

    def test_an_empty_key_variable_is_named(self, on_anthropic, anthropic_lists, monkeypatch):
        provider = anthropic_lists([_MODEL])
        monkeypatch.delenv(_KEY_VAR)

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and _KEY_VAR in reason
        assert provider.asked_with == []

    def test_a_key_refused_lists_nothing(self, on_anthropic, anthropic_lists):
        anthropic_lists([])

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and _KEY_VAR in reason

    def test_a_model_it_does_not_serve_is_named(self, on_anthropic, anthropic_lists):
        anthropic_lists(["claude-autre-modele", f"{_MODEL}-bis"])

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and repr(_MODEL) in reason

    def test_a_key_of_another_provider_is_named_as_such(
        self, on_anthropic, anthropic_lists, monkeypatch,
    ):
        provider = anthropic_lists([_MODEL])
        monkeypatch.setenv(_KEY_VAR, "sk-or-cle-inventee-0000")

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and _KEY_VAR in reason and "Anthropic key" in reason
        assert provider.asked_with == []

    def test_the_provider_is_read_as_the_backend_reads_it(
        self, on_anthropic, anthropic_lists, monkeypatch,
    ):
        anthropic_lists([_MODEL])
        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", " Anthropic ")

        assert helpers.judge_llm_unavailable_reason() is None

    def test_a_backend_that_raises_is_a_reason_not_a_crash(self, on_anthropic, monkeypatch):
        import jarvis.llm

        def broken(settings, model=None):
            raise OSError("invented failure")

        monkeypatch.setattr(jarvis.llm, "get_llm_backend", broken)

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and "OSError" in reason


@pytest.mark.unit
class TestOnTheOtherProviders:

    def test_a_provider_the_backend_does_not_know_is_named(self, monkeypatch, no_http):
        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "fournisseur-invente")

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None
        assert "EVAL_LLM_PROVIDER" in reason and "fournisseur-invente" in reason

    def test_an_endpoint_answering_no_is_named_by_its_host_alone(self, monkeypatch):
        import requests

        class _Refused:
            status_code = 401

        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(
            helpers, "EVAL_LLM_BASE_URL",
            "https://passerelle.example.invalid/v1?jeton=jeton-invente",
        )
        monkeypatch.setattr(requests, "get", lambda url, **kwargs: _Refused())

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None
        assert "passerelle.example.invalid" in reason and "401" in reason
        assert "jeton-invente" not in reason

    def test_an_openai_compatible_endpoint_without_an_address_says_so(
        self, monkeypatch, no_http,
    ):
        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "openai_compatible")
        monkeypatch.setattr(helpers, "EVAL_LLM_BASE_URL", "")

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and "EVAL_LLM_BASE_URL" in reason

    def test_ollama_out_of_reach_is_named_with_its_address(self, monkeypatch):
        import requests

        def unreachable(url, **kwargs):
            raise requests.ConnectionError("refused")

        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "ollama")
        monkeypatch.setattr(helpers, "JUDGE_BASE_URL", "http://127.0.0.1:1")
        monkeypatch.setattr(requests, "get", unreachable)

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and "http://127.0.0.1:1" in reason

    def test_a_model_ollama_has_not_pulled_is_named(self, monkeypatch):
        import requests

        class _Tags:
            status_code = 200

            @staticmethod
            def json():
                return {"models": [{"name": "autre-modele-invente:7b"}]}

        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "ollama")
        monkeypatch.setattr(helpers, "JUDGE_MODEL", "modele-local-invente:2b")
        monkeypatch.setattr(requests, "get", lambda url, **kwargs: _Tags())

        reason = helpers.judge_llm_unavailable_reason()

        assert reason is not None and "modele-local-invente:2b" in reason

    def test_a_model_ollama_has_is_available(self, monkeypatch):
        import requests

        class _Tags:
            status_code = 200

            @staticmethod
            def json():
                return {"models": [{"name": "modele-local-invente:2b"}]}

        monkeypatch.setattr(helpers, "EVAL_LLM_PROVIDER", "ollama")
        monkeypatch.setattr(helpers, "JUDGE_MODEL", "modele-local-invente:2b")
        monkeypatch.setattr(requests, "get", lambda url, **kwargs: _Tags())

        assert helpers.judge_llm_unavailable_reason() is None
