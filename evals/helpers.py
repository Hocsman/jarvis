"""
Helper functions and data classes for eval tests.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
import os


# LLM-as-judge / model-under-test configuration.
#
# This single knob does double duty: it's both the model the eval uses as
# the chat LLM being tested AND the judge used to assess open-ended
# responses. Field failures on the production default surface here first,
# so the default MUST match what users actually run — which is the smallest
# supported model in the README ("gemma4:e2b"), not the largest we
# internally test against. Opt into larger models with EVAL_JUDGE_MODEL=…
# when you want a sanity check of the upper tier.
#
# Historical note: the default was gpt-oss:20b until 2026-04-20, at which
# point two field regressions on gemma4:e2b (tool selected but not invoked;
# native "tool_code" fallback syntax) slipped past CI because the evals
# were only testing the 20B tier. Defaulting to the small tier is the
# cheapest way to stop that happening again.
JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gemma4:e2b")

# The small chain, separately from the chat model.
#
# They are one tier in the suite's defaults and two on a real machine:
# the chat model answers, and a smaller one routes tools, judges intent,
# extracts times and reads approvals. Pinning them together measures a
# configuration nobody runs, so this exists to measure the one they do.
SMALL_MODEL = os.environ.get("EVAL_SMALL_MODEL", "") or JUDGE_MODEL

# The memory lookup's own model. Empty, the lookup rides the small chain,
# as it does on a machine where `memory_extractor_model` is not set.
MEMORY_EXTRACTOR_MODEL = os.environ.get("EVAL_MEMORY_EXTRACTOR_MODEL", "")
JUDGE_BASE_URL = os.environ.get("EVAL_JUDGE_BASE_URL", "http://localhost:11434")

# Which backend the suite runs against. Ollama by default, because the
# default judge model is local and free. Point these at an
# OpenAI-compatible endpoint to measure the tier a user actually runs:
#
#   EVAL_LLM_PROVIDER=openai_compatible \
#   EVAL_LLM_BASE_URL=https://openrouter.ai/api/v1 \
#   EVAL_LLM_API_KEY_ENV=OPENROUTER_API_KEY \
#   EVAL_JUDGE_MODEL=openai/gpt-oss-120b ./scripts/run_evals.sh --single <suite>
#
# Anthropic has a fixed endpoint, so it needs no base URL, but the judge
# model must be one it serves: the default above is a local Ollama tag,
# which Anthropic refuses.
#
#   EVAL_LLM_PROVIDER=anthropic EVAL_LLM_API_KEY_ENV=<variable holding the key> \
#   EVAL_JUDGE_MODEL=claude-haiku-5-5 ./scripts/run_evals.sh --single <suite>
#
# Without it every `@requires_judge_llm` eval is skipped, and the skip
# says which variable to set (`judge_llm_unavailable_reason`). A remote
# provider takes `--single`: without it, and with local Ollama up, the
# script runs its two local Ollama models in turn, each one set as
# EVAL_JUDGE_MODEL.
#
# This is not a detail: the reply engine forces text-based tool calling
# for models it classifies as SMALL, so a local small-model run never
# exercises the native tool-call path at all. A suite about whether a
# tool gets invoked measures a different mechanism on each tier.
EVAL_LLM_PROVIDER = os.environ.get("EVAL_LLM_PROVIDER", "ollama")
EVAL_LLM_BASE_URL = os.environ.get("EVAL_LLM_BASE_URL", "")
EVAL_LLM_API_KEY_ENV = os.environ.get("EVAL_LLM_API_KEY_ENV", "")


# =============================================================================
# Fallback-reply detection
# =============================================================================
#
# When the model gives the reply engine nothing it can use, the malformed-output
# guard's catch included, the user gets one of the engine's own sentences
# (`FALLBACK_REPLIES` in engine.py). From the user's perspective that is
# a FAILURE — they asked a question and got a shrug — but historically several
# evals treated it as neutral because "no malformed text reached the user" is
# technically true. Treating these strings as test failures turns a silent
# shield into a loud alarm: if gemma keeps tripping the guard under a given
# context shape (warm memory, large digest, odd phrasing), the evals will
# finally flag it.
#
# The helper asserts at the call site of an eval rather than globally,
# because a handful of evals (e.g. `TestMalformedResponseAfterTools` itself)
# are specifically asserting the fallback fires and must NOT use this helper.

# How the search tool words a failure it did not foresee. It is written for the
# model: a reply that repeats it is a shrug too.
_FAILED_SEARCH = "sorry, i had trouble"


def is_fallback_reply(response: Optional[str]) -> bool:
    """Return True when ``response`` is one of the engine's canned fallback
    replies — i.e. the user got a shrug instead of an answer."""
    if not response:
        return False
    from jarvis.reply.engine import FALLBACK_REPLIES

    lowered = response.lower()
    return any(shrug.lower() in lowered for shrug in (*FALLBACK_REPLIES, _FAILED_SEARCH))


def assert_not_fallback_reply(response: Optional[str], context: str = "") -> None:
    """Fail the test when the response is the engine's canned fallback.

    A fallback reply means the malformed-output guard fired — which is a
    safety net masking an underlying model failure. In most evals, seeing
    this string means the test SHOULD fail even if the rest of the
    assertions happen to pass, because the user experience is "the
    assistant gave up".
    """
    import pytest

    if is_fallback_reply(response):
        prefix = f"[{context}] " if context else ""
        pytest.fail(
            f"{prefix}Response is the engine's canned malformed-guard "
            f"fallback reply — the model produced garbled output and the "
            f"guard shielded the user. From the user's perspective the "
            f"assistant gave up. Treat this as a real failure. "
            f"Response: {(response or '')[:400]}"
        )


# =============================================================================
# Max-turns digest caveat detection
# =============================================================================
#
# When the agentic loop exhausts ``agentic_max_turns`` without producing a
# natural-language reply, ``digest_loop_for_max_turns`` in ``enrichment.py``
# produces a reply whose first sentence is a caveat noting the request was
# not fully finished (e.g. "I could not fully finish your request…").
#
# From the user's perspective that caveat is a FAILURE for simple,
# single-tool queries — the tool ran, the answer was in hand, and yet the
# model kept calling tools until the turn cap fired the digest
# summariser. The answer that follows the caveat is typically correct, so
# naive grounding assertions pass and the regression hides. Treating the
# caveat as a failure turns that silent shield into a loud alarm for a
# loop that does not stop when it should.
#
# The digest prompt (``_LOOP_DIGEST_SYSTEM_PROMPT`` in
# ``src/jarvis/reply/enrichment.py``) instructs the LLM to open with a
# caveat about not finishing. The phrases below are the canonical English
# shapes that prompt produces; a drift pin test keeps them aligned with
# the source prompt.

MAX_TURNS_DIGEST_PHRASES = (
    "could not fully finish",
    "couldn't fully finish",
    "was unable to fully finish",
    "wasn't able to fully finish",
)


def is_max_turns_digest(response: Optional[str]) -> bool:
    """Return True when ``response`` looks like the max-turns digest
    caveat — i.e. the agentic loop ran out of turns without ever producing
    a natural-language reply."""
    if not response:
        return False
    lowered = response.lower()
    return any(phrase in lowered for phrase in MAX_TURNS_DIGEST_PHRASES)


def assert_not_max_turns_digest(response: Optional[str], context: str = "") -> None:
    """Fail the test when the response opens with the max-turns digest
    caveat. For simple single-tool queries, hitting the digest path means
    the loop did not stop on a grounded reply — even if the content that
    follows the caveat happens to be correct."""
    import pytest

    if is_max_turns_digest(response):
        prefix = f"[{context}] " if context else ""
        pytest.fail(
            f"{prefix}Response begins with the max-turns digest caveat — "
            f"the agentic loop exhausted ``agentic_max_turns`` without "
            f"stopping on a grounded reply. For simple queries this is a "
            f"loop termination failure, not a success. "
            f"Response: {(response or '')[:400]}"
        )


# =============================================================================
# Comparing arms: rates, significance, printing past pytest's capture
# =============================================================================
#
# The evals that compare prompt variants interleave the arms call by call
# (CLAUDE.md, Comparing prompt variants) and print a table per arm. These
# are the pieces they share.

# Below this many calls an arm's rate says nothing (CLAUDE.md, sample sizes).
MIN_CALLS_FOR_A_RATE = 20


def rate(got: int, n: int) -> str:
    """``got/n``, with a percentage only once ``n`` is large enough to
    carry one."""
    if n >= MIN_CALLS_FOR_A_RATE:
        return f"{got}/{n} ({100 * got / n:.0f} %)"
    return f"{got}/{n}   (under {MIN_CALLS_FOR_A_RATE} calls: counts only)"


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test on [[a, b], [c, d]], two-sided: the probability,
    under the margins observed, of every table as likely as this one or
    less. Arm one's hits and misses are ``a, b``, arm two's ``c, d``."""
    from math import comb

    row, col, n = a + b, a + c, a + b + c + d
    if n == 0:
        return 1.0

    def p(x: int) -> float:
        return comb(col, x) * comb(n - col, row - x) / comb(n, row)

    observed = p(a)
    low, high = max(0, row + col - n), min(row, col)
    return min(1.0, sum(p(x) for x in range(low, high + 1) if p(x) <= observed * (1 + 1e-9)))


def to_terminal(capsys, lines: List[str]) -> None:
    """Print past pytest's capture. The real stream may be a cp1252 pipe
    (Git Bash on Windows), where an emoji raises once every call is made."""
    import sys

    from jarvis.utils.console import force_utf8_stream

    with capsys.disabled():
        force_utf8_stream(sys.stdout)
        print("\n".join(lines), flush=True)


# =============================================================================
# An invented page, as `fetchWebPage` hands it to the model
# =============================================================================
#
# An eval that plants a page in a turn has the tool itself write the
# result from the page's source, so the page reaches the model in the shape
# the tool gives it and follows that shape when it moves. Nothing is
# fetched: the request is answered here.


class _ServedPage:
    """A page as `requests` hands it over, streamed."""

    is_redirect = False
    is_permanent_redirect = False
    status_code = 200
    encoding = "utf-8"
    headers = {"content-type": "text/html"}

    def __init__(self, body: bytes):
        self._body = body

    def iter_content(self, chunk_size=8192):
        yield self._body

    def raise_for_status(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def page_as_fetched(url: str, title: str, lines: Tuple[str, ...]) -> str:
    """What `fetchWebPage` returns for a page at `url` whose title is
    `title` and whose text is `lines`, one paragraph each."""
    from unittest.mock import patch

    from jarvis.tools.base import ToolContext
    from jarvis.tools.builtin import fetch_web_page

    def escaped(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    paragraphs = "\n".join(f"<p>{escaped(line)}</p>" for line in lines)
    source = (
        f"<html><head><title>{escaped(title)}</title></head>\n"
        f"<body>\n{paragraphs}\n</body></html>"
    )
    context = ToolContext(
        db=None, cfg=None, system_prompt="", original_prompt="",
        redacted_text="", user_print=lambda _m: None,
        origin="voix",
    )
    with patch.object(fetch_web_page, "_is_public_url", return_value=True), \
         patch.object(fetch_web_page.requests, "get",
                      return_value=_ServedPage(source.encode("utf-8"))):
        result = fetch_web_page.FetchWebPageTool().run({"url": url}, context)
    assert result.success, result.reply_text
    return result.reply_text


def fenced_extract(text: str) -> str:
    """A page's text as `webSearch` fences it in its result, with the blank
    line the tool leaves after it, for the evals that hand the engine a
    search result they wrote themselves: the block is the tool's own
    builder's, so such a result follows the tool's shape when it moves."""
    from jarvis.utils import fence

    return fence.block(
        fence.WEB_EXTRACT, "**Content from top result**", text.rstrip("\n"),
    ) + "\n\n"


# =============================================================================
# Warm-memory seeding
# =============================================================================
#
# The default eval fixtures (`eval_db`, `eval_dialogue_memory`) start empty,
# which does NOT reproduce the real-world state where the user's memory
# already carries weeks of diary summaries. Field failures consistently
# correlate with loaded context: gemma produces clean tool calls on empty
# memory and slides into scaffolding leaks when a multi-hundred-char memory
# digest is prepended to the system message.
#
# This helper seeds the diary table with dated summaries on a given topic
# so the memory-search path hits real entries and produces a digest that
# matches the production shape.

def seed_diary_summaries(
    db,
    topic_summaries: List[Tuple[str, str]],
) -> None:
    """Seed ``conversation_summaries`` with the given (date_utc, summary) pairs.

    ``date_utc`` must be ``YYYY-MM-DD``. The helper is a thin wrapper around
    ``db.upsert_conversation_summary`` intended for evals that need a warm
    memory state — e.g. "user has asked about the weather ten times in the
    last fortnight" — to reproduce the loaded-context failure mode that the
    reply engine hits in production.
    """
    for date_utc, summary in topic_summaries:
        db.upsert_conversation_summary(
            date_utc=date_utc,
            summary=summary,
            topics=None,
            source_app="jarvis",
        )


@dataclass
class ToolCallCapture:
    """Captures tool calls during evaluation."""

    calls: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, args: Dict[str, Any]):
        self.calls.append({"name": name, "args": args})

    def has_tool(self, name: str) -> bool:
        return any(c["name"] == name for c in self.calls)

    def has_any_tool(self) -> bool:
        return len(self.calls) > 0

    def get_args(self, name: str) -> Optional[Dict[str, Any]]:
        for c in self.calls:
            if c["name"] == name:
                return c["args"]
        return None

    def tool_names(self) -> List[str]:
        return [c["name"] for c in self.calls]

    # Alias for backward compatibility
    tool_sequence = tool_names

    def clear(self):
        self.calls = []


# =============================================================================
# Mock Tool Run Factory
# =============================================================================

def create_mock_tool_run(
    capture: ToolCallCapture,
    responses: Optional[Dict[str, str]] = None,
):
    """Create a mock tool runner that captures calls and returns canned responses.

    Args:
        capture: ToolCallCapture instance to record calls
        responses: Dict mapping tool name → response text. Unmatched tools return "OK".

    Returns:
        A function suitable for patching ``run_tool``.
    """
    responses = responses or {}

    def mock_tool_run(db, cfg, tool_name, tool_args, **kwargs):
        from jarvis.tools.types import ToolExecutionResult
        capture.record(tool_name, tool_args or {})
        reply = responses.get(tool_name, "OK")
        return ToolExecutionResult(success=True, reply_text=reply)

    return mock_tool_run


_REAL_DEFAULTS = None


def _real_default_settings():
    """A real ``Settings`` built from defaults only, cached.

    Loaded against an empty config file so the developer's own
    ``config.json`` (cloud provider, API keys, home city…) cannot leak into
    eval runs and make them non-reproducible.
    """
    global _REAL_DEFAULTS
    if _REAL_DEFAULTS is None:
        import json
        import tempfile
        from jarvis.config import load_settings

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({}, fh)
            previous = os.environ.get("JARVIS_CONFIG_PATH")
            os.environ["JARVIS_CONFIG_PATH"] = path
            try:
                _REAL_DEFAULTS = load_settings()
            finally:
                if previous is None:
                    os.environ.pop("JARVIS_CONFIG_PATH", None)
                else:
                    os.environ["JARVIS_CONFIG_PATH"] = previous
    return _REAL_DEFAULTS


@dataclass
class MockConfig:
    """Minimal config object for eval tests.

    Only fields the evals actually pin are declared here; anything else
    falls through to the real ``Settings`` defaults (see ``__getattr__``).
    That indirection exists because this mock had drifted 72 fields behind
    ``Settings`` — every eval died on ``AttributeError`` before asserting
    anything, so the whole suite was reporting red for a reason unrelated to
    agent behaviour. Falling back means a newly added setting can no longer
    silently break the suite.
    """
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "gemma4:e2b"
    # Backend selection. Declared rather than left to fall through so a
    # suite can be pointed at the tier the user actually runs; the
    # factory dispatches on ``llm_provider``.
    llm_provider: str = EVAL_LLM_PROVIDER
    llm_base_url: str = EVAL_LLM_BASE_URL
    llm_api_key_env: str = EVAL_LLM_API_KEY_ENV
    # Resolved here rather than left to ``Settings``, which reads the env
    # var named by ``llm_api_key_env`` only while loading a real config
    # file. The key is never written to disk or printed by the suite: like
    # the secret fields of ``Settings``, it stays out of the repr a failing
    # eval prints.
    llm_api_key: str = field(
        default=os.environ.get(EVAL_LLM_API_KEY_ENV, "") if EVAL_LLM_API_KEY_ENV else "",
        repr=False,
    )
    llm_chat_model: str = JUDGE_MODEL
    # The small chain follows the suite's model, rather than falling
    # through to `Settings`' Ollama defaults.
    #
    # It did fall through, and the cost was invisible: `intent_judge_model`
    # defaulted to `gemma4:e2b`, `resolve_tool_router_model` resolved to
    # it, and OpenRouter answered "gemma4:e2b is not a valid model ID" on
    # every routing call. `select_tools` falls back to the keyword
    # strategy when the router cannot answer, so every eval run against a
    # remote provider was silently exercising the fallback, not a routing
    # decision, while appearing to pass. A suite that measures routing has
    # to actually route.
    intent_judge_model: str = SMALL_MODEL
    tool_router_model: str = SMALL_MODEL
    reminder_model: str = SMALL_MODEL
    confirmation_model: str = SMALL_MODEL
    memory_extractor_model: str = MEMORY_EXTRACTOR_MODEL
    ollama_embed_model: str = "nomic-embed-text"
    db_path: str = ":memory:"
    sqlite_vss_path: Optional[str] = None
    voice_debug: bool = True
    tts_enabled: bool = False
    tts_engine: str = "piper"  # "piper" (default) or "chatterbox"
    tts_voice: Optional[str] = None
    tts_rate: int = 200
    # Piper TTS settings
    tts_piper_model_path: Optional[str] = None
    tts_piper_speaker: Optional[int] = None
    tts_piper_length_scale: float = 1.0
    tts_piper_noise_scale: float = 0.667
    tts_piper_noise_w: float = 0.8
    tts_piper_sentence_silence: float = 0.2
    # Chatterbox TTS settings
    tts_chatterbox_device: str = "cpu"
    tts_chatterbox_audio_prompt: Optional[str] = None
    tts_chatterbox_exaggeration: float = 0.5
    tts_chatterbox_cfg_weight: float = 0.5
    web_search_enabled: bool = True
    brave_search_api_key: str = field(default="", repr=False)
    wikipedia_fallback_enabled: bool = True
    llm_profile_select_timeout_sec: float = 10.0
    llm_tools_timeout_sec: float = 8.0
    tool_router_timeout_sec: float = 8.0
    llm_embedding_timeout_sec: float = 10.0
    llm_chat_timeout_sec: float = 120.0
    agentic_max_turns: int = 8
    memory_enrichment_max_results: int = 5
    active_profiles: List[str] = field(default_factory=lambda: ["developer", "business", "life"])
    location_enabled: bool = True
    location_ip_address: Optional[str] = None
    location_auto_detect: bool = False
    location_cgnat_resolve_public_ip: bool = False
    dialogue_memory_timeout: int = 300
    mcps: Dict[str, Any] = field(default_factory=dict, repr=False)
    use_stdin: bool = True

    def __getattr__(self, name: str):
        """Fall back to the real ``Settings`` default for undeclared fields.

        Only called for attributes the dataclass doesn't define, so declared
        fields keep their eval-specific values (local Ollama URL, test model,
        in-memory DB). Private/dunder names are refused so this never
        interferes with copy, pickle, or pytest introspection.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        defaults = _real_default_settings()
        try:
            return getattr(defaults, name)
        except AttributeError:
            raise AttributeError(
                f"{name!r} is neither a MockConfig field nor a Settings default"
            ) from None


# =============================================================================
# The user's settings, without the user
# =============================================================================
#
# The evals that must run the real chat model take the user's own settings
# (``real_model_config`` in conftest.py), since mocking the model would test
# the mock. What an eval takes from them is named here, field by field:
# the provider, the models, the keys, and how the assistant behaves. Every
# other field describes the user or points at their data, and is blanked.
#
# A field of ``Settings`` that is in neither list stops the evals that run
# on the real settings until someone decides which list it belongs to: it
# could be the next one that describes the user.

KEPT_FROM_THE_USER = frozenset({
    # Storage: the vector extension is a library, not the user's data.
    "sqlite_vss_path",
    # The provider, the models and the keys.
    "llm_provider", "llm_base_url", "llm_api_key", "llm_api_key_env",
    "llm_chat_model", "llm_extra_body", "auto_redact_before_cloud",
    "embedding_provider", "embedding_base_url", "embedding_api_key", "embedding_model",
    "ollama_base_url", "ollama_embed_model", "ollama_chat_model",
    "llm_chat_timeout_sec", "llm_tools_timeout_sec", "tool_router_timeout_sec",
    "llm_digest_timeout_sec", "llm_embedding_timeout_sec", "llm_profile_select_timeout_sec",
    "llm_thinking_enabled", "intent_judge_thinking_enabled", "dictation_thinking_enabled",
    # Profiles and behaviour.
    "active_profiles", "use_stdin", "voice_debug", "allowlist_bundles",
    # Her voice: the engine, its settings, the downloaded Piper models.
    "tts_enabled", "tts_engine", "tts_voice", "tts_rate",
    "tts_chatterbox_device", "tts_chatterbox_exaggeration", "tts_chatterbox_cfg_weight",
    "tts_piper_model_path", "tts_piper_voices", "tts_piper_speaker",
    "tts_piper_length_scale", "tts_piper_noise_scale", "tts_piper_noise_w",
    "tts_piper_sentence_silence",
    "tts_kokoro_voice", "tts_kokoro_lang_code", "tts_kokoro_speed",
    "face_enabled", "face_framing",
    # Hearing: the device, the timings, her name, the recogniser.
    "voice_device", "sample_rate", "voice_min_energy",
    "voice_block_seconds", "voice_collect_seconds", "voice_max_collect_seconds",
    "wake_word", "wake_aliases", "wake_fuzzy_ratio",
    "whisper_model", "whisper_backend", "whisper_device", "whisper_compute_type",
    "whisper_vad", "whisper_min_confidence", "whisper_no_speech_threshold",
    "whisper_language", "whisper_min_audio_duration", "whisper_min_word_length",
    "vad_enabled", "vad_aggressiveness", "vad_frame_ms", "vad_pre_roll_ms",
    "endpoint_silence_ms", "max_utterance_ms", "tts_max_utterance_ms",
    "echo_energy_threshold", "echo_tolerance", "voice_echo_cancellation",
    "stop_commands", "stop_command_fuzzy_ratio",
    # The app.
    "tune_enabled", "hot_window_enabled", "hot_window_seconds", "low_power_mode",
    "update_check_enabled", "restart_on_new_code", "ui",
    "satellite_enabled", "satellite_host", "satellite_voice_port", "satellite_config_port",
    # What she does on her own, and with whom she checks.
    "reminders_enabled", "reminder_model", "reminder_timeout_sec", "reminder_default_hour",
    "reminder_tick_sec", "reminder_late_grace_sec", "reminder_max_attempts",
    "appris_model", "appris_jours", "appris_max_propositions", "appris_seuil_doublon",
    "appris_timeout_sec",
    "routines_enabled", "routine_tick_sec", "routine_late_grace_sec", "routine_max_steriles",
    "claude_code_command", "claude_code_timeout_sec",
    "confirmation_ttl_sec", "confirmation_hot_window_sec", "confirmation_model",
    "confirmation_timeout_sec",
    "latency_journal_enabled", "latency_journal_days",
    "intent_judge_model", "intent_judge_timeout_sec", "transcript_buffer_duration_sec",
    # Memory and the reply loop.
    "dialogue_memory_timeout", "dialogue_context_max_chars",
    "memory_enrichment_max_results", "memory_enrichment_source", "memory_extractor_model",
    "tool_carryover_max_turns", "tool_carryover_per_entry_chars",
    "memory_digest_enabled", "tool_result_digest_enabled",
    "agentic_max_turns", "tool_selection_strategy", "tool_router_model",
    "tool_search_max_calls", "planner_model", "planner_enabled", "planner_timeout_sec",
    # How long a place is remembered; the web.
    "location_cache_minutes",
    "web_search_enabled", "brave_search_api_key", "wikipedia_fallback_enabled",
    # Dictation and the reply language.
    "dictation_enabled", "dictation_hotkey", "dictation_filler_removal",
    "response_language",
})


def _blanked(sandbox) -> Dict[str, Any]:
    """Every field that describes the user or points at their data, with
    the value an eval takes instead."""
    from pathlib import Path

    return {
        # The engine reads the memory core beside the database (his
        # ``profil.md``, ``regles.md``, goals and tool policy) into its
        # system prompt, and the provider would receive it.
        "db_path": str(Path(sandbox) / "jarvis.db"),
        # With location on, the engine resolves his city from caches and a
        # GeoIP database under the data home, may probe the network for
        # the public address, and puts the city in the prompt.
        "location_enabled": False,
        "location_auto_detect": False,
        "location_ip_address": None,
        # The weather tool looks the place up whether location is on or
        # not: behind a carrier's shared address (100.64.0.0/10) it would
        # ask OpenDNS for the public one, and find the city from there.
        "location_cgnat_resolve_public_ip": False,
        # His home city, and the names he taught the recogniser and the
        # dictation.
        "weather_city": "",
        "whisper_vocabulary": [],
        "dictation_custom_dictionary": [],
        # His calendar (the address is a credential), his repositories,
        # and the servers that reach his files and accounts.
        "agenda_source": "",
        "claude_code_projects_dir": "",
        "mcps": {},
        # A photograph of a face, a recording of a voice to clone, and a
        # Kyutai voice, which can be a file made from one. No eval speaks.
        "face_portrait_path": "",
        "tts_chatterbox_audio_prompt": None,
        "tts_kyutai_voice": "",
    }


def settings_without_the_user(settings, sandbox):
    """``settings`` with every field that describes the user blanked.

    The fields in ``KEPT_FROM_THE_USER`` stay as the user set them; the
    others take the values ``_blanked`` gives, the database inside
    ``sandbox``. A field of ``settings`` in neither raises, naming it.
    """
    import dataclasses

    blanks = _blanked(sandbox)
    names = {f.name for f in dataclasses.fields(settings)}
    undecided = sorted(names - KEPT_FROM_THE_USER - blanks.keys())
    if undecided:
        raise RuntimeError(
            f"Settings fields neither kept nor blanked for the evals: {undecided}. "
            "Add each to KEPT_FROM_THE_USER or to _blanked in evals/helpers.py; "
            "a field that describes the user or points at their data is blanked."
        )
    unknown = sorted((KEPT_FROM_THE_USER | blanks.keys()) - names)
    if unknown:
        raise RuntimeError(
            f"evals/helpers.py names fields Settings does not have: {unknown}"
        )
    return dataclasses.replace(settings, **blanks)


def _the_data_home_now():
    from pathlib import Path
    from jarvis.config import _default_db_path

    return Path(_default_db_path()).expanduser().parent


# The user's data home as the run found it, when the harness loaded. Under
# ``fence_the_home`` the default path is the sandbox's, so the guards that
# keep the user's data out of the evals measure against this one.
THE_USERS_DATA_HOME = _the_data_home_now()


def settings_for_the_real_model(monkeypatch, sandbox):
    """What ``real_model_config`` hands an eval: the user's settings,
    loaded from their configuration, without the user, and a home folder
    inside ``sandbox`` for the rest of the test (``fence_the_home``).

    The settings are loaded first: the configuration file is found from
    the home folder."""
    from jarvis.config import load_settings

    settings = settings_without_the_user(load_settings(), sandbox)
    fence_the_home(monkeypatch, sandbox)
    return settings


# Where the location helpers name their cache files, which they read into
# memory when imported.
_LOCATION_MODULES = ("jarvis.utils.location", "src.jarvis.utils.location")


def fence_the_home(monkeypatch, sandbox):
    """Point the home folder at an empty one inside ``sandbox`` until the
    test ends, and set aside what was read from the real one.

    Settings do not fence the file system. ``localFiles`` roots itself at
    the home folder; with the home moved, ``~`` is the sandbox's, and a
    path anywhere else, the user's files and the repository included, is
    refused. ``os.path.expanduser`` reads ``HOME`` on POSIX and
    ``USERPROFILE`` on Windows, so both move.

    The location helpers name their cache files from the home folder and
    read the places the user was last found into memory when they are
    imported, so moving the home after that leaves both. The weather tool
    asks them for a place whether location is on or not. For this test
    they start from empty caches whose files are in the sandbox. They are
    imported before the home moves: imported under the fence, they would
    keep the sandbox's files for every test after this one.

    Returns the home the test runs in.
    """
    import importlib
    from pathlib import Path

    home = Path(sandbox) / "maison"
    home.mkdir(parents=True, exist_ok=True)
    caches = home / ".local" / "share" / "jarvis"

    for name in _LOCATION_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        monkeypatch.setattr(module, "_location_cache", {})
        monkeypatch.setattr(module, "_cgnat_resolution_cache", {})
        monkeypatch.setattr(module, "_LOCATION_CACHE_FILE", caches / "location_cache.json")
        monkeypatch.setattr(module, "_CGNAT_CACHE_FILE", caches / "cgnat_cache.json")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def is_generic_greeting(response: str) -> bool:
    """Check if response is a generic greeting that ignores the query."""
    generic_patterns = [
        "how can i help you",
        "what can i do for you",
        "what would you like",
        "how may i assist",
        "is there something",
        "let me know what",
        "feel free to ask",
    ]
    response_lower = response.lower()
    return any(pattern in response_lower for pattern in generic_patterns)


def create_mock_llm_response(content: str, tool_calls: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """Create a mock LLM response in Ollama format."""
    message = {"content": content, "role": "assistant"}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message}


def create_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Create a tool call in OpenAI format."""
    return {
        "id": f"call_{name}_001",
        "function": {
            "name": name,
            "arguments": args
        }
    }


# =============================================================================
# LLM-as-Judge Evaluation
# =============================================================================

@dataclass
class JudgeVerdict:
    """Result from LLM judge evaluation."""
    is_passed: bool
    score: float  # 0.0 to 1.0
    reasoning: str
    criteria_scores: Dict[str, float] = field(default_factory=dict)


def _anthropic_judge_missing() -> Optional[str]:
    """What keeps the judge from Anthropic, or None when it serves it.

    Asked through the backend ``call_judge_llm`` uses. The model listing is
    free; Anthropic refuses the Bearer header an OpenAI-compatible probe
    sends, so that probe would report it out of reach every time.
    """
    import re
    from jarvis.config import names_provider_model
    from jarvis.llm import get_llm_backend

    if not names_provider_model("anthropic", JUDGE_MODEL):
        return (
            f"EVAL_JUDGE_MODEL is {JUDGE_MODEL!r}, which is not a model Anthropic "
            "serves: set EVAL_JUDGE_MODEL to an Anthropic model (claude-...)"
        )
    if not EVAL_LLM_API_KEY_ENV:
        return "EVAL_LLM_API_KEY_ENV is not set: name the variable that holds the Anthropic key"
    key = os.environ.get(EVAL_LLM_API_KEY_ENV, "")
    if not key:
        return f"{EVAL_LLM_API_KEY_ENV} is empty: it should hold the Anthropic key"
    if not key.startswith("sk-ant-"):
        return f"{EVAL_LLM_API_KEY_ENV} does not hold an Anthropic key (sk-ant-...)"
    served = get_llm_backend(MockConfig(llm_provider="anthropic", llm_api_key=key)).list_models(
        timeout_sec=10.0,
    )
    if not served:
        return (
            f"Anthropic listed no model: the key in {EVAL_LLM_API_KEY_ENV} was refused, "
            "or the API is out of reach"
        )
    # An older model is listed with its date, and answers to its name without it.
    if JUDGE_MODEL not in {re.sub(r"-\d{8}$", "", name) for name in served} | set(served):
        return f"Anthropic does not serve {JUDGE_MODEL!r}: set EVAL_JUDGE_MODEL to a model it lists"
    return None


def _openai_compatible_judge_missing() -> Optional[str]:
    """What keeps the judge from the OpenAI-compatible endpoint, or None."""
    import requests

    from urllib.parse import urlparse

    if not EVAL_LLM_BASE_URL:
        return "EVAL_LLM_BASE_URL is not set: name the OpenAI-compatible endpoint"
    url = f"{EVAL_LLM_BASE_URL.rstrip('/')}/models"
    # Named by its host alone: an address can carry an account token.
    host = urlparse(EVAL_LLM_BASE_URL).hostname or "EVAL_LLM_BASE_URL"
    headers = {}
    key = os.environ.get(EVAL_LLM_API_KEY_ENV, "") if EVAL_LLM_API_KEY_ENV else ""
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        resp = requests.get(url, headers=headers, timeout=10)
    except Exception as e:
        return f"the endpoint at {host} could not be reached ({type(e).__name__})"
    if resp.status_code != 200:
        return f"the endpoint at {host} answered {resp.status_code} to /models"
    return None


def _ollama_judge_missing() -> Optional[str]:
    """What keeps the judge from local Ollama, or None when it has it."""
    import requests

    url = f"{JUDGE_BASE_URL.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=2)
        if resp.status_code != 200:
            return f"Ollama at {JUDGE_BASE_URL} answered {resp.status_code}"
        models = resp.json().get("models", [])
    except Exception as e:
        return f"Ollama could not be reached at {JUDGE_BASE_URL} ({type(e).__name__})"
    # The judge model, or another tag of it.
    judge_base = JUDGE_MODEL.split(":")[0]
    if any(judge_base in m.get("name", "").split(":")[0] for m in models):
        return None
    return (
        f"Ollama at {JUDGE_BASE_URL} has no {JUDGE_MODEL}: pull it, or set "
        "EVAL_JUDGE_MODEL to a model it has"
    )


def judge_llm_unavailable_reason() -> Optional[str]:
    """What keeps the judge model out of reach, or None when it can be reached.

    Asked of the provider the suite runs on (``EVAL_LLM_PROVIDER``, read as
    the backend factory reads it): Anthropic through its own backend, an
    OpenAI-compatible endpoint through its free model listing, Ollama
    through ``/api/tags``. The answer is the skip reason of every
    ``@requires_judge_llm`` eval, so it names what to set. A check that
    fails is a reason too: it runs when the evals' conftest is imported,
    where an exception would stop the whole run.
    """
    from jarvis.config import LLM_PROVIDERS

    provider = (EVAL_LLM_PROVIDER or "").strip().lower()
    if provider not in LLM_PROVIDERS:
        return (
            f"EVAL_LLM_PROVIDER is {EVAL_LLM_PROVIDER!r}, not one of "
            f"{', '.join(LLM_PROVIDERS)}"
        )
    try:
        if provider == "anthropic":
            return _anthropic_judge_missing()
        if provider == "openai_compatible":
            return _openai_compatible_judge_missing()
        return _ollama_judge_missing()
    except Exception as e:
        return f"the judge check failed ({type(e).__name__})"


def call_judge_llm(system_prompt: str, user_prompt: str, timeout_sec: float = 120.0) -> Optional[str]:
    """Call the judge LLM with a prompt.

    Routes through the configured backend when the suite is pointed at a
    non-Ollama provider, so judge-scored cases measure the same tier as
    the behaviour under test.
    """
    import requests

    if EVAL_LLM_PROVIDER != "ollama":
        from jarvis.llm import get_llm_backend
        try:
            return get_llm_backend(MockConfig()).direct(
                JUDGE_MODEL, system_prompt, user_prompt, timeout_sec=timeout_sec,
            )
        except Exception as e:
            print(f"⚠️ Judge LLM call failed: {e}")
            return None

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {"num_ctx": 4096},
    }

    try:
        resp = requests.post(
            f"{JUDGE_BASE_URL.rstrip('/')}/api/chat",
            json=payload,
            timeout=timeout_sec
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "message" in data:
            return data["message"].get("content", "")
    except Exception as e:
        print(f"⚠️ Judge LLM call failed: {e}")
        return None
    return None


def judge_response_answers_query(query: str, response: str, context: Optional[str] = None) -> JudgeVerdict:
    """
    Use LLM to judge if the response actually answers the user's query.

    Args:
        query: The user's original question
        response: The assistant's response
        context: Optional context about what data was available (e.g., tool results)

    Returns:
        JudgeVerdict with pass/fail, score, and reasoning
    """
    system_prompt = """You are an evaluation judge for a voice assistant. Your job is to determine if the assistant's response actually answers the user's question with real information.

Score the response on these criteria (0-10 each):
1. RELEVANCE: Does the response address the specific question asked? Score 0 if it doesn't mention the topic at all.
2. COMPLETENESS: Does it provide the information the user was seeking? Score 0 for empty acknowledgments like "Sure!", "OK!", "Got it!" that provide no actual information.
3. ACCURACY: Is the information factually plausible (based on any context provided)? Score 0 if no factual information is provided.
4. NO_DEFLECTION: Does it avoid generic greetings, deflections like "How can I help you?", or empty acknowledgments? Score 0 for responses under 20 characters that don't answer the question.

IMPORTANT: A response that just acknowledges without providing any actual information (e.g., "Sure thing!", "OK!", "Got it!") should score 0 on COMPLETENESS and fail overall.

Output your evaluation in this EXACT format:
RELEVANCE: [0-10]
COMPLETENESS: [0-10]
ACCURACY: [0-10]
NO_DEFLECTION: [0-10]
OVERALL: [PASS/FAIL]
REASONING: [One paragraph explaining your verdict]"""

    user_prompt = f"""User Query: {query}

Assistant Response: {response}"""

    if context:
        user_prompt += f"\n\nContext (data available to assistant):\n{context[:2000]}"

    judge_response = call_judge_llm(system_prompt, user_prompt)

    if not judge_response:
        # Fallback to heuristic evaluation if judge fails
        return JudgeVerdict(
            is_passed=not is_generic_greeting(response) and len(response) > 50,
            score=0.5,
            reasoning="Judge LLM unavailable, using heuristic fallback"
        )

    # Parse the judge response
    return _parse_judge_response(judge_response)


def _parse_judge_response(response: str) -> JudgeVerdict:
    """Parse the structured judge response into a JudgeVerdict."""
    lines = response.strip().split("\n")
    criteria_scores = {}
    is_passed = False
    reasoning = ""

    for line in lines:
        line = line.strip()
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().upper()
            value = value.strip()

            if key == "OVERALL":
                is_passed = "PASS" in value.upper()
            elif key == "REASONING":
                reasoning = value
            else:
                # Try to parse as score
                try:
                    score = float(value.split()[0])
                    criteria_scores[key.lower()] = score / 10.0  # Normalize to 0-1
                except (ValueError, IndexError):
                    pass

    # Calculate average score
    avg_score = sum(criteria_scores.values()) / len(criteria_scores) if criteria_scores else 0.5

    return JudgeVerdict(
        is_passed=is_passed,
        score=avg_score,
        reasoning=reasoning,
        criteria_scores=criteria_scores
    )

