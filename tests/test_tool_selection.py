"""Tests for tool selection strategies."""

import pytest
from unittest.mock import MagicMock

from jarvis.tools.selection import (
    select_tools,
    ToolSelectionStrategy,
    _tokenise,
    _build_tool_keywords,
    _ALWAYS_INCLUDED,
    _RELATIVE_THRESHOLD,
)


def _embedding_backend(text_to_vec=None, fail=False):
    """Build a MagicMock embedding backend whose ``embed`` looks up text by
    substring match against ``text_to_vec`` (a dict). Falls back to a zero
    vector for unmatched text. ``fail=True`` makes embed always return None."""
    backend = MagicMock()
    if fail:
        backend.embed.return_value = None
        return backend

    def _embed(text, model, timeout_sec=10.0):
        if text_to_vec is None:
            return [0.0] * 4
        for key, vec in text_to_vec.items():
            if key in text.lower():
                return vec
        return [0.0] * 4

    backend.embed.side_effect = _embed
    return backend


def _llm_backend(direct_fn=None, return_value=None, raises=None):
    """Build a MagicMock chat backend whose ``direct`` returns or raises."""
    backend = MagicMock()
    if raises is not None:
        backend.direct.side_effect = raises
    elif direct_fn is not None:
        backend.direct.side_effect = direct_fn
    else:
        backend.direct.return_value = return_value
    return backend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeTool:
    """Minimal tool stand-in for testing."""
    def __init__(self, name: str, description: str):
        self._name = name
        self._description = description

    @property
    def name(self):
        return self._name

    @property
    def description(self):
        return self._description


class FakeToolSpec:
    """Minimal ToolSpec stand-in for testing."""
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description


def _builtin():
    """Return a small set of fake builtin tools."""
    return {
        "webSearch": FakeTool("webSearch", "Search the web using DuckDuckGo for current information, news, or general queries."),
        "getWeather": FakeTool("getWeather", "Get current weather conditions."),
        "setReminder": FakeTool("setReminder", "Set a reminder the user asks to be told later."),
        "getTime": FakeTool("getTime", "Tell the time in a city or timezone."),
        "screenshot": FakeTool("screenshot", "Capture a selected screen region and OCR the text."),
        "localFiles": FakeTool("localFiles", "Safely read, write, list, append, or delete files within your home directory."),
        "stop": FakeTool("stop", "End the current conversation."),
    }


def _mcp():
    """Return a small set of fake MCP tools."""
    return {
        "homeassistant__turn_on": FakeToolSpec("homeassistant__turn_on", "Turn on a smart home device."),
    }


# ---------------------------------------------------------------------------
# Enum
# ---------------------------------------------------------------------------

class TestToolSelectionStrategy:

    @pytest.mark.unit
    def test_enum_values(self):
        assert ToolSelectionStrategy.ALL.value == "all"
        assert ToolSelectionStrategy.KEYWORD.value == "keyword"
        assert ToolSelectionStrategy.EMBEDDING.value == "embedding"
        assert ToolSelectionStrategy.LLM.value == "llm"

    @pytest.mark.unit
    def test_enum_from_string(self):
        assert ToolSelectionStrategy("all") == ToolSelectionStrategy.ALL
        assert ToolSelectionStrategy("keyword") == ToolSelectionStrategy.KEYWORD
        assert ToolSelectionStrategy("embedding") == ToolSelectionStrategy.EMBEDDING
        assert ToolSelectionStrategy("llm") == ToolSelectionStrategy.LLM

    @pytest.mark.unit
    def test_invalid_value_raises(self):
        with pytest.raises(ValueError):
            ToolSelectionStrategy("banana")


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

class TestTokenise:

    @pytest.mark.unit
    def test_basic_tokenise(self):
        tokens = _tokenise("What's the weather in London?")
        assert "weather" in tokens
        assert "london" in tokens
        assert "the" not in tokens
        assert "in" not in tokens

    @pytest.mark.unit
    def test_empty_string(self):
        assert _tokenise("") == []


class TestBuildToolKeywords:

    @pytest.mark.unit
    def test_camel_case_split(self):
        kw = _build_tool_keywords("fetchWebPage", "Fetch content from a URL.")
        assert "fetch" in kw
        assert "web" in kw
        assert "page" in kw

    @pytest.mark.unit
    def test_description_tokens(self):
        kw = _build_tool_keywords("getWeather", "Get current weather conditions.")
        assert "weather" in kw
        assert "conditions" in kw


# ---------------------------------------------------------------------------
# Strategy: all
# ---------------------------------------------------------------------------

class TestAllStrategy:

    @pytest.mark.unit
    def test_returns_everything(self):
        result = select_tools("hello", _builtin(), _mcp(), strategy=ToolSelectionStrategy.ALL)
        assert len(result) == len(_builtin()) + len(_mcp())

    @pytest.mark.unit
    def test_default_strategy_is_all(self):
        result = select_tools("hello", _builtin(), _mcp())
        assert len(result) == len(_builtin()) + len(_mcp())


# ---------------------------------------------------------------------------
# Strategy: keyword
# ---------------------------------------------------------------------------

class TestKeywordStrategy:

    @pytest.mark.unit
    def test_weather_query_selects_weather_tool(self):
        result = select_tools("what's the weather in London", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "getWeather" in result

    @pytest.mark.unit
    def test_weather_query_excludes_irrelevant(self):
        result = select_tools("what's the weather in London", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "setReminder" not in result
        assert "screenshot" not in result

    @pytest.mark.unit
    def test_time_query_selects_time_tool(self):
        """The overlap is on whole words: a query reaches a tool through a
        word its name or description carries."""
        result = select_tools("what time is it in Tokyo", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "getTime" in result
        assert "getWeather" not in result

    @pytest.mark.unit
    def test_search_query_selects_web_search(self):
        result = select_tools("search for python tutorials", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "webSearch" in result

    @pytest.mark.unit
    def test_stop_always_included(self):
        result = select_tools("what's the weather", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "stop" in result

    @pytest.mark.unit
    def test_the_mandatory_tools_come_in_the_same_order_in_every_process(self):
        """The planner reads the catalogue in this order, and a small one
        plans differently when `remember` moves. An order that depended on
        the process would make the same sentence behave differently from
        one start of the assistant to the next, and an eval measure one
        draw of it."""
        import os
        import subprocess
        import sys
        from pathlib import Path

        src = Path(__file__).resolve().parents[1] / "src"
        script = (
            "from jarvis.tools.selection import select_tools, ToolSelectionStrategy\n"
            "class T:\n"
            "    def __init__(self, n, d): self.name, self.description = n, d\n"
            "tools = {n: T(n, d) for n, d in [\n"
            "    ('getWeather', 'Get current weather conditions.'),\n"
            "    ('stop', 'End the conversation.'),\n"
            "    ('remember', 'Store a fact about the user.'),\n"
            "    ('forget', 'Retire a stored fact.')]}\n"
            "print(select_tools('weather', tools, {}, strategy=ToolSelectionStrategy.KEYWORD))\n"
        )
        orders = set()
        for seed in ("1", "3", "6"):
            done = subprocess.run(
                [sys.executable, "-c", script],
                env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(src)},
                capture_output=True, text=True, timeout=60,
            )
            assert done.returncode == 0, done.stderr
            orders.add(done.stdout.strip().splitlines()[-1])

        assert len(orders) == 1, f"the catalogue order depends on the process: {orders}"

    @pytest.mark.unit
    def test_a_query_no_tool_shares_a_word_with_gets_only_the_always_included_tools(self):
        """Nothing matched is not a reason to offer everything: a small chat
        model handed the whole catalogue picks badly or not at all, and the
        reply engine's toolSearchTool is how the model widens the list."""
        builtin = _builtin()
        builtin["remember"] = FakeTool("remember", "Save something to long-term memory.")
        builtin["forget"] = FakeTool("forget", "Retire a stored fact.")

        result = select_tools("hmm", builtin, _mcp(), strategy=ToolSelectionStrategy.KEYWORD)

        assert result == [t for t in _ALWAYS_INCLUDED if t in builtin]

    @pytest.mark.unit
    @pytest.mark.parametrize("query", ["Какая завтра погода?", "明日の天気は？", "?!"])
    def test_a_query_with_no_word_the_tokeniser_reads_gets_only_the_always_included_tools(self, query):
        """A sentence in a script the keyword index does not read leaves no
        token to score, which is the same as nothing matching."""
        result = select_tools(query, _builtin(), _mcp(), strategy=ToolSelectionStrategy.KEYWORD)

        assert result == ["stop"]

    @pytest.mark.unit
    def test_mcp_tools_included(self):
        result = select_tools("turn on the lights", _builtin(), _mcp(), strategy=ToolSelectionStrategy.KEYWORD)
        assert "homeassistant__turn_on" in result

    @pytest.mark.unit
    def test_file_query_selects_local_files(self):
        result = select_tools("read the config file", _builtin(), {}, strategy=ToolSelectionStrategy.KEYWORD)
        assert "localFiles" in result


# ---------------------------------------------------------------------------
# Strategy: embedding
# ---------------------------------------------------------------------------

class TestEmbeddingStrategy:

    @pytest.mark.unit
    def test_selects_similar_tools(self):
        """Weather query should rank getWeather highest."""
        backend = _embedding_backend({
            "weather": [1.0, 0.0, 0.0, 0.0],      # query + weather tool
            "search": [0.0, 1.0, 0.0, 0.0],
            "reminder": [0.0, 0.0, 1.0, 0.0],
            "time": [0.0, 0.0, 1.0, 0.0],
            "screen": [0.0, 0.0, 0.0, 1.0],
            "file": [0.1, 0.1, 0.1, 0.1],
            "conversation": [0.1, 0.1, 0.1, 0.1],
        })
        result = select_tools(
            "what's the weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.EMBEDDING,
            embedding_backend=backend,
            embed_model="nomic-embed-text",
        )
        assert "getWeather" in result

    @pytest.mark.unit
    def test_stop_always_included(self):
        """Stop tool must be present even if not semantically matched."""
        backend = _embedding_backend({"weather": [1.0, 0.0, 0.0, 0.0]})
        result = select_tools(
            "what's the weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.EMBEDDING,
            embedding_backend=backend,
            embed_model="nomic-embed-text",
        )
        assert "stop" in result

    @pytest.mark.unit
    def test_failed_query_embedding_falls_back(self):
        """If query embedding fails, fall back to all tools."""
        backend = _embedding_backend(fail=True)
        result = select_tools(
            "anything",
            _builtin(), _mcp(),
            strategy=ToolSelectionStrategy.EMBEDDING,
            embedding_backend=backend,
            embed_model="nomic-embed-text",
        )
        assert len(result) == len(_builtin()) + len(_mcp())

    @pytest.mark.unit
    def test_no_embedding_backend_falls_back_to_all(self):
        """When no embedding backend is supplied (e.g. unconfigured runtime),
        the embedding strategy degrades to returning the full catalogue
        rather than crashing."""
        result = select_tools(
            "anything",
            _builtin(), _mcp(),
            strategy=ToolSelectionStrategy.EMBEDDING,
            embed_model="nomic-embed-text",
        )
        assert len(result) == len(_builtin()) + len(_mcp())

    @pytest.mark.unit
    def test_returns_minimum_tools(self):
        """Should return at least _MIN_SELECTED tools even if similarity is low."""
        call_count = [0]
        def _embed(text, model, timeout_sec=10.0):
            call_count[0] += 1
            if call_count[0] == 1:  # query
                return [1.0, 0.0, 0.0, 0.0]
            return [0.0, 0.0, 0.0, 1.0]
        backend = MagicMock()
        backend.embed.side_effect = _embed

        result = select_tools(
            "something obscure",
            _builtin(), {},
            strategy=ToolSelectionStrategy.EMBEDDING,
            embedding_backend=backend,
            embed_model="nomic-embed-text",
        )
        assert len(result) >= 3

    @pytest.mark.unit
    def test_relative_threshold_filters_low_similarity(self):
        """Relative threshold keeps only tools near the top score, not everything."""
        import math

        strong = [0.9, 0.436, 0, 0]
        s_norm = math.sqrt(sum(x*x for x in strong))
        strong = [x / s_norm for x in strong]

        good = [0.88, 0.475, 0, 0]
        g_norm = math.sqrt(sum(x*x for x in good))
        good = [x / g_norm for x in good]

        weak = [0.4, 0.917, 0, 0]
        w_norm = math.sqrt(sum(x*x for x in weak))
        weak = [x / w_norm for x in weak]

        mock_map = {
            "weather": [1.0, 0.0, 0.0, 0.0],     # query
            "get weather": strong,                  # getWeather → high sim
            "web search": good,                     # webSearch → just above cutoff
            "set reminder": weak,                   # setReminder → low sim
            "get time": weak,                       # getTime → low sim
            "screen": weak,                         # screenshot → low sim
            "file": weak,                           # localFiles → low sim
        }

        backend = _embedding_backend(mock_map)

        result = select_tools(
            "what's the weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.EMBEDDING,
            embedding_backend=backend,
            embed_model="nomic-embed-text",
        )

        # Strong and good matches must be included
        assert "getWeather" in result
        assert "webSearch" in result

        # stop is always included
        assert "stop" in result

        # Fewer tools than total — the relative threshold actually filtered
        total_non_stop = len([t for t in _builtin() if t != "stop"])
        selected_non_stop = len([t for t in result if t != "stop"])
        assert selected_non_stop < total_non_stop, (
            f"Expected fewer than {total_non_stop} tools but got {selected_non_stop}: {result}"
        )


# ---------------------------------------------------------------------------
# Strategy: llm
# ---------------------------------------------------------------------------

class TestLLMStrategy:

    @pytest.mark.unit
    def test_parses_comma_separated_response(self):
        backend = _llm_backend(return_value="webSearch, getWeather")
        result = select_tools(
            "what's the weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "webSearch" in result
        assert "getWeather" in result
        assert "stop" in result
        # A pick the router made itself is not a fallback.
        assert result.degraded is False

    @pytest.mark.unit
    def test_none_response_returns_only_mandatory(self):
        backend = _llm_backend(return_value="none")
        result = select_tools(
            "hello",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert result == ["stop"]
        assert result.degraded is False

    @pytest.mark.unit
    def test_llm_failure_falls_back_to_keyword(self):
        """When the router LLM raises (timeout, network, etc.) the fallback is
        keyword scoring — not the full catalogue. A 30+-tool fall-open kills
        small chat models (they choke on 41-tool prompts) and pins the
        conversation cache to "everything"; keyword narrowing preserves at
        least some routing on tool-name overlap with the query."""
        backend = _llm_backend(raises=TimeoutError("LLM timed out"))
        result = select_tools(
            "weather in London",
            _builtin(), _mcp(),
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        # Keyword strategy on "weather" picks getWeather (its name + desc both
        # contain "weather"); irrelevant tools like getTime must NOT appear.
        assert "getWeather" in result
        assert "getTime" not in result
        assert "homeassistant__turn_on" not in result
        # The pick is flagged so a caller that caches picks leaves it out.
        assert result.degraded is True

    @pytest.mark.unit
    def test_empty_response_falls_back_to_keyword(self):
        """Empty router response is treated identically to a hard failure:
        fall back to keyword scoring rather than to the full catalogue."""
        backend = _llm_backend(return_value="")
        result = select_tools(
            "weather report",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "getWeather" in result
        assert "getTime" not in result
        assert result.degraded is True

    @pytest.mark.unit
    def test_no_llm_backend_falls_back_to_keyword(self):
        """When no LLM backend is supplied (e.g. unconfigured runtime), the
        LLM strategy degrades to keyword scoring rather than crashing."""
        result = select_tools(
            "weather in London",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_model="test",
        )
        assert "getWeather" in result
        assert "getTime" not in result
        assert result.degraded is True

    @pytest.mark.unit
    def test_unparseable_response_falls_back_to_keyword(self):
        """When the router response is non-empty but no token matches a known
        tool name (small-model garbage), the fallback is keyword scoring.
        Field trace: a small router occasionally produces text like "I think
        we should..." that the parser strips to nothing — pre-fix this fell
        open to all 41 tools; post-fix it narrows on query keywords."""
        backend = _llm_backend(return_value="I think we should pick one")
        builtin = _builtin()
        mcp = {"chrome-devtools__navigate_page": FakeToolSpec(
            "chrome-devtools__navigate_page",
            "Navigate the browser to a given URL.",
        )}
        result = select_tools(
            "navigate to youtube.com",
            builtin,
            mcp,
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        # Keyword scoring matches "navigate" → chrome-devtools__navigate_page.
        assert "chrome-devtools__navigate_page" in result
        # The full catalogue must NOT be returned — that's the regression we're
        # fixing (small-model 41-tool overload).
        assert len(result) < len(builtin) + len(mcp)
        assert result.degraded is True

    @pytest.mark.unit
    @pytest.mark.parametrize("answer", [None, "", "I think we should pick one"])
    def test_a_router_that_gave_up_on_a_query_no_tool_shares_offers_only_the_always_included_tools(
        self, answer
    ):
        """The router gave up and the keyword strategy found nothing either:
        the whole catalogue is never what goes out (112 tools and 33k prompt
        tokens on the first exchange after a start, when this was measured)."""
        builtin = _builtin()
        builtin["remember"] = FakeTool("remember", "Save something to long-term memory.")
        backend = _llm_backend(return_value=answer)

        result = select_tools(
            "Какая завтра погода?",
            builtin, _mcp(),
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )

        assert list(result) == [t for t in _ALWAYS_INCLUDED if t in builtin]
        assert result.degraded is True

    @pytest.mark.unit
    def test_a_router_naming_only_a_mandatory_tool_is_trusted(self):
        """"remember that I am vegetarian" is a query the router answers
        with one tool that happens to be mandatory. Reading that as "the
        router found nothing" would hand a small model the whole
        catalogue, and small models pick the wrong tool from a long list."""
        builtin = _builtin()
        builtin["remember"] = FakeTool("remember", "Save something to long-term memory.")
        backend = _llm_backend(return_value="remember")

        result = select_tools(
            "remember that I am vegetarian",
            builtin,
            {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )

        assert "remember" in result
        assert len(result) < len(builtin), (
            f"Expected a narrow selection, got the whole catalogue: {result}"
        )

    @pytest.mark.unit
    def test_ignores_hallucinated_tool_names(self):
        backend = _llm_backend(return_value="webSearch, nonExistentTool, getWeather")
        result = select_tools(
            "search and weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "webSearch" in result
        assert "getWeather" in result

    @pytest.mark.unit
    def test_parses_markdown_and_backtick_wrapped_names(self):
        """Chatty routers wrap names in backticks, bullets, or JSON brackets.
        The parser must strip that formatting before matching — a literal
        `webSearch` should resolve to the tool called webSearch, not be
        silently dropped as an unknown token."""
        backend = _llm_backend(return_value="- `webSearch`, * `getWeather`, [setReminder]")
        result = select_tools(
            "chatty router",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "webSearch" in result
        assert "getWeather" in result
        assert "setReminder" in result

    @pytest.mark.unit
    def test_a_name_written_in_another_case_reaches_its_tool(self):
        """A small router reading a long catalogue writes camelCase names in
        lower case ("readagenda"). The answer names the right tool: it is
        offered under its own name, and the turn is not handed to the
        keyword strategy."""
        backend = _llm_backend(return_value="getweather, SETREMINDER")
        result = select_tools(
            "a question the router understood",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert result[:2] == ["getWeather", "setReminder"]
        assert not result.degraded
        assert "getweather" not in result and "SETREMINDER" not in result

    @pytest.mark.unit
    def test_one_tool_named_in_two_cases_is_offered_once(self):
        backend = _llm_backend(return_value="getweather, getWeather")
        result = select_tools(
            "weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert result.count("getWeather") == 1

    @pytest.mark.unit
    def test_an_mcp_tool_named_in_another_case_reaches_its_tool(self):
        backend = _llm_backend(return_value="HomeAssistant__Turn_On")
        result = select_tools(
            "turn the lamp on",
            _builtin(), _mcp(),
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert result[0] == "homeassistant__turn_on"
        assert not result.degraded

    @pytest.mark.unit
    def test_a_name_two_tools_share_apart_from_case_reaches_neither_unless_exact(self):
        """Two tools of one server whose names differ only in case: a token
        in a third casing cannot say which one the router meant, so it names
        neither. A token written exactly as one of them still names that one."""
        builtin = _builtin()
        mcp = {
            "homeassistant__turn_on": FakeToolSpec("homeassistant__turn_on", "Turn on a smart home device."),
            "homeassistant__Turn_On": FakeToolSpec("homeassistant__Turn_On", "Turn on a smart home scene."),
        }

        # A query no description shares a word with, so a router answer
        # thrown away cannot be rescued by the keyword strategy.
        ambiguous = select_tools(
            "plugh",
            builtin, mcp,
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=_llm_backend(return_value="HOMEASSISTANT__TURN_ON"),
            llm_model="test",
        )
        assert not set(mcp) & set(ambiguous)
        assert ambiguous.degraded

        exact = select_tools(
            "plugh",
            builtin, mcp,
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=_llm_backend(return_value="homeassistant__Turn_On"),
            llm_model="test",
        )
        assert exact[0] == "homeassistant__Turn_On"
        assert "homeassistant__turn_on" not in exact
        assert not exact.degraded

    @pytest.mark.unit
    def test_the_log_pairs_each_offered_name_with_how_the_router_wrote_it(self, monkeypatch):
        """The debug line shows what the router wrote beside the tool it
        reached, for the tools offered only: a name the cap drops is not
        reported as matched."""
        from jarvis.tools import selection
        from jarvis.tools.selection import _LLM_MAX_SELECTED

        lines = []
        monkeypatch.setattr(selection, "debug_log", lambda message, *a, **k: lines.append(message))
        builtin = _builtin()
        others = [n for n in builtin if n not in ("getWeather", "setReminder")]
        assert len(others) >= _LLM_MAX_SELECTED - 1
        answer = ["getweather"] + others[: _LLM_MAX_SELECTED - 1] + ["SETREMINDER"]

        result = select_tools(
            "a question the router understood",
            builtin, {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=_llm_backend(return_value=", ".join(answer)),
            llm_model="test",
        )

        assert "getWeather" in result and "setReminder" not in result
        recased = [line for line in lines if "another case" in line]
        assert len(recased) == 1
        assert "getweather -> getWeather" in recased[0]
        assert "setReminder" not in recased[0] and "SETREMINDER" not in recased[0]

    @pytest.mark.unit
    def test_an_exact_answer_logs_no_name_in_another_case(self, monkeypatch):
        from jarvis.tools import selection

        lines = []
        monkeypatch.setattr(selection, "debug_log", lambda message, *a, **k: lines.append(message))
        select_tools(
            "weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=_llm_backend(return_value="getWeather"),
            llm_model="test",
        )
        assert not [line for line in lines if "another case" in line]

    @pytest.mark.unit
    def test_a_mandatory_tool_named_in_another_case_is_trusted(self):
        backend = _llm_backend(return_value="STOP")
        result = select_tools(
            "stop talking",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert not result.degraded
        assert "stop" in result

    @pytest.mark.unit
    def test_caps_chatty_router_output_at_max(self):
        """A router that echoes the whole catalogue must still produce a
        compact selection — the hard cap guarantees downstream prompt size."""
        from jarvis.tools.selection import _LLM_MAX_SELECTED

        backend = _llm_backend(
            return_value="webSearch, getWeather, setReminder, getTime, screenshot, localFiles, homeassistant__turn_on"
        )
        result = select_tools(
            "arbitrary query",
            _builtin(), _mcp(),
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        non_mandatory = [t for t in result if t not in _ALWAYS_INCLUDED]
        assert len(non_mandatory) <= _LLM_MAX_SELECTED, (
            f"Expected at most {_LLM_MAX_SELECTED} non-mandatory tools, got "
            f"{len(non_mandatory)}: {non_mandatory}"
        )
        assert non_mandatory[0] == "webSearch"
        assert "nonExistentTool" not in result

    @pytest.mark.unit
    def test_context_hint_splits_into_known_facts_and_recent_dialogue(self):
        """When the hint carries a 'Recent dialogue' subsection, the router
        prompt must surface facts and dialogue under separate labels so the
        router can read a short follow-up ("I'm in London") as a continuation
        of the prior turn rather than as standalone idle chatter."""
        captured = {}

        def _direct(model, sys, user, timeout_sec=8.0, **kwargs):
            captured["sys"] = sys
            captured["user"] = user
            return "getWeather"

        backend = _llm_backend(direct_fn=_direct)

        hint = (
            "Current local time: Sunday, 2026-04-20 17:42 (Europe/London).\n\n"
            "Recent dialogue (short-term memory):\n"
            "- user: what's the weather like?\n"
            "- assistant: Sure, where should I check?"
        )
        select_tools(
            "I'm in London",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
            context_hint=hint,
        )

        assert "KNOWN FACTS" in captured["user"]
        assert "RECENT DIALOGUE" in captured["user"]
        dialogue_idx = captured["user"].index("RECENT DIALOGUE")
        assert "where should I check" in captured["user"][dialogue_idx:]
        assert "continuation" in captured["sys"].lower()

    @pytest.mark.unit
    def test_context_hint_without_dialogue_uses_known_facts_only(self):
        """When the hint carries no dialogue subsection (first turn, no
        recent messages), the router must still work: the facts flow
        through under the KNOWN FACTS label with no dialogue block."""
        captured = {}

        def _direct(model, sys, user, timeout_sec=8.0, **kwargs):
            captured["user"] = user
            return "getWeather"

        backend = _llm_backend(direct_fn=_direct)

        hint = "Current local time: Sunday, 2026-04-20 17:42 (Europe/London)."
        select_tools(
            "what's the weather?",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
            context_hint=hint,
        )

        assert "KNOWN FACTS" in captured["user"]
        assert "RECENT DIALOGUE" not in captured["user"]

    @pytest.mark.unit
    def test_catalogue_precedes_dynamic_hint_in_user_prompt(self):
        """KV-cache discipline: the mostly-static tool catalogue must open
        the user prompt so consecutive router calls share a long prefix even
        as the time/dialogue hint drifts. The hint rides after the catalogue,
        and the query stays the final token."""
        captured = {}

        def _direct(model, sys, user, timeout_sec=8.0, **kwargs):
            captured["user"] = user
            return "getWeather"

        backend = _llm_backend(direct_fn=_direct)

        hint = (
            "Current local time: Sunday, 2026-04-20 17:42 (Europe/London).\n\n"
            "Recent dialogue (short-term memory):\n"
            "- user: what's the weather like?\n"
            "- assistant: Sure, where should I check?"
        )
        select_tools(
            "I'm in London",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
            context_hint=hint,
        )

        user = captured["user"]
        assert user.index("Available tools:") < user.index("KNOWN FACTS"), (
            "catalogue must precede the dynamic hint block"
        )
        assert user.index("KNOWN FACTS") < user.index("User query:"), (
            "hint must precede the query so the query stays the final token"
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("empty_model", ["", "   ", None])
    def test_empty_or_whitespace_model_short_circuits_to_keyword(self, empty_model):
        """When llm_model is empty, None, or whitespace, the router must
        short-circuit to keyword selection without invoking the backend."""
        called = False

        def _direct(model, sys, user, timeout_sec=8.0, **kwargs):
            nonlocal called
            called = True
            return "getWeather"

        backend = _llm_backend(direct_fn=_direct)
        tools = select_tools(
            "search the web for weather",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model=empty_model,
        )

        assert not called, "backend.direct() should not be called when model is empty"
        assert "webSearch" in tools
        assert tools.degraded is True



# ---------------------------------------------------------------------------
# URL cue
# ---------------------------------------------------------------------------

class TestUrlCue:
    """A pasted URL is a deterministic cue the small router can miss: the
    page-fetching tool joins the selection whichever strategy answered."""

    def _with_fetch(self):
        tools = _builtin()
        tools["fetchWebPage"] = FakeTool(
            "fetchWebPage", "Fetch and read the content of a page from an address.")
        return tools

    @pytest.mark.unit
    def test_a_router_miss_still_offers_the_page_tool_on_a_url(self):
        backend = _llm_backend(return_value="webSearch")
        result = select_tools(
            "qu'est-ce que tu penses de https://example.com ?",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "fetchWebPage" in result
        assert "webSearch" in result
        assert result.degraded is False

    @pytest.mark.unit
    def test_no_url_means_no_forced_page_tool(self):
        backend = _llm_backend(return_value="webSearch")
        result = select_tools(
            "qu'est-ce que tu penses de cette idée ?",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "fetchWebPage" not in result

    @pytest.mark.unit
    def test_keyword_strategy_gets_the_cue_too(self):
        # "weather" narrows keyword scoring to getWeather alone; the URL adds
        # the page tool on top of what scoring picked.
        result = select_tools(
            "weather on https://example.com",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.KEYWORD,
        )
        assert "getWeather" in result
        assert "setReminder" not in result  # the pick really was narrow
        assert "fetchWebPage" in result

    @pytest.mark.unit
    def test_www_prefix_counts_as_a_url(self):
        backend = _llm_backend(return_value="none")
        result = select_tools(
            "lis www.example.com",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "fetchWebPage" in result

    @pytest.mark.unit
    def test_a_dotted_word_is_not_a_url(self):
        backend = _llm_backend(return_value="none")
        result = select_tools(
            "ouvre requirements.txt",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "fetchWebPage" not in result

    @pytest.mark.unit
    def test_the_cue_survives_a_degraded_router(self):
        backend = _llm_backend(raises=TimeoutError("router down"))
        result = select_tools(
            "search the web for https://example.com",
            self._with_fetch(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert result.degraded is True
        assert "fetchWebPage" in result

    @pytest.mark.unit
    def test_the_cue_is_a_noop_without_the_tool_in_the_catalogue(self):
        backend = _llm_backend(return_value="webSearch")
        result = select_tools(
            "lis https://example.com",
            _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend,
            llm_model="test",
        )
        assert "fetchWebPage" not in result


# ---------------------------------------------------------------------------
# A tool's name in a sentence
# ---------------------------------------------------------------------------

class TestAToolNameInASentence:
    """A search for a tool's exact name finds it, but that is
    ``toolSearchTool``'s doing (builtin/tool_search.spec.md, Name cue), not
    ``select_tools``'s. The pre-loop router reads what the user said, and a
    word of it that happens to be a tool's name is no request for the tool:
    the sentence gets what the router makes of it."""

    @pytest.mark.unit
    def test_a_spoken_word_that_is_a_tool_name_does_not_offer_the_tool(self):
        backend = _llm_backend(return_value="none")
        result = select_tools(
            "j'ai vu un screenshot marrant hier soir", _builtin(), {},
            strategy=ToolSelectionStrategy.LLM,
            llm_backend=backend, llm_model="test",
        )
        assert "screenshot" not in result
