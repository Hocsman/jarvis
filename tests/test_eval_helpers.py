"""Unit tests for shared eval helpers.

These helpers shape what the eval suite actually measures — specifically
the fallback-reply detection that turns the malformed-output guard from
a silent shield into a loud failure. Pinning the helpers at unit level
means a helper that no longer knows the sentences of
``src/jarvis/reply/engine.py`` is caught without needing to run a live
LLM eval. ``test_what_she_says_without_an_answer.py`` checks that each way
of giving up says one of them.
"""

from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_EVALS = _ROOT / "evals"
if str(_EVALS) not in sys.path:
    sys.path.insert(0, str(_EVALS))

from helpers import (  # noqa: E402
    MAX_TURNS_DIGEST_PHRASES,
    assert_not_fallback_reply,
    assert_not_max_turns_digest,
    is_fallback_reply,
    is_max_turns_digest,
)
from jarvis.reply.engine import FALLBACK_REPLIES, UNREADABLE_ANSWER_REPLY  # noqa: E402


class TestIsFallbackReply:
    """The helper must recognise every sentence the reply engine gives up
    with."""

    def test_empty_and_none_are_not_fallback(self):
        assert is_fallback_reply(None) is False
        assert is_fallback_reply("") is False

    @pytest.mark.parametrize("sentence", FALLBACK_REPLIES)
    @pytest.mark.parametrize("as_replied", ["{}", "{}\n", "Bon. {}"])
    def test_canned_fallbacks_are_flagged(self, sentence, as_replied):
        reply = as_replied.format(sentence)
        assert is_fallback_reply(reply), (
            f"Helper should flag {reply!r} as a reply that gives up."
        )

    def test_a_failed_search_repeated_word_for_word_is_flagged(self):
        """The text of the search tool's own failure is written for the
        model. A reply that is only that text answers nothing either."""
        assert is_fallback_reply("Sorry, I had trouble performing the web search.")

    @pytest.mark.parametrize(
        "reply",
        [
            "The weather in Hackney is 14°C and partly cloudy.",
            "I found three results: Annie Lennox, Lulu, and Shirley Manson.",
            "Sure — I opened YouTube for you.",
            "I don't have that information, but I can search for it.",
            "Désolée, je n'ai pas pu ouvrir cette page, mais j'ai trouvé la date ailleurs.",
            "Je n'ai pas bien compris la fin de l'article, le début parle de la météo.",
        ],
    )
    def test_real_replies_are_not_flagged(self, reply):
        assert not is_fallback_reply(reply), (
            f"Helper must NOT flag genuine replies: {reply!r}"
        )


class TestAssertNotFallbackReply:
    def test_passes_on_real_reply(self):
        # Should not raise.
        assert_not_fallback_reply("Today is sunny in Hackney.", context="weather")

    def test_fails_on_canned_fallback(self):
        # pytest.fail raises _pytest.outcomes.Failed, which inherits from
        # BaseException (not Exception), so catch the broader type.
        with pytest.raises(BaseException) as exc_info:
            assert_not_fallback_reply(
                UNREADABLE_ANSWER_REPLY,
                context="weather-warm-memory",
            )
        # Context tag should show up in the message so failing evals point
        # at the specific parametrised variant.
        assert "weather-warm-memory" in str(exc_info.value)

    def test_passes_on_empty(self):
        # Empty response is a separate failure mode (no text at all),
        # not the malformed-guard fallback — don't conflate them.
        assert_not_fallback_reply("", context="x")
        assert_not_fallback_reply(None, context="x")


class TestIsMaxTurnsDigest:
    """The helper must recognise the canonical caveat shapes the
    ``digest_loop_for_max_turns`` summariser produces."""

    def test_empty_and_none_are_not_digest(self):
        assert is_max_turns_digest(None) is False
        assert is_max_turns_digest("") is False

    @pytest.mark.parametrize(
        "reply",
        [
            "I could not fully finish your request. I found the weather is 8°C.",
            "I couldn't fully finish this. I found the London forecast looks cloudy today.",
            "I was unable to fully finish the request, but I got the forecast.",
            "I wasn't able to fully finish that, but here's what I found.",
            # Case-insensitive match.
            "I COULD NOT FULLY FINISH YOUR REQUEST.",
        ],
    )
    def test_caveats_are_flagged(self, reply):
        assert is_max_turns_digest(reply), (
            f"Helper should flag {reply!r} as the max-turns digest caveat."
        )

    @pytest.mark.parametrize(
        "reply",
        [
            "The weather in Hackney is 14°C and partly cloudy.",
            "I found three results: Annie Lennox, Lulu, and Shirley Manson.",
            "Sure — I opened YouTube for you.",
            # "Finish" appearing in a non-caveat sentence must not trigger.
            "You can finish the task by pressing enter.",
        ],
    )
    def test_real_replies_are_not_flagged(self, reply):
        assert not is_max_turns_digest(reply), (
            f"Helper must NOT flag genuine replies: {reply!r}"
        )


class TestMaxTurnsPhrasesAgainstEnrichmentSource:
    """Drift pin: every phrase in ``MAX_TURNS_DIGEST_PHRASES`` must
    correspond to the caveat instruction in the digest prompt source.
    If the prompt's caveat wording is changed, the phrase list must be
    updated in lockstep or the eval silently stops catching the leak.
    """

    def test_digest_prompt_mentions_fully_finish(self):
        src = (_ROOT / "src" / "jarvis" / "reply" / "enrichment.py").read_text(encoding="utf-8")
        # The digest prompt instructs the LLM to open with a caveat about
        # not being able to fully finish; the anchor phrase here is
        # ``fully finish``, which is the semantic core every canonical
        # phrase in MAX_TURNS_DIGEST_PHRASES shares.
        assert "fully finish" in src.lower(), (
            "Digest prompt in enrichment.py no longer contains the "
            "'fully finish' caveat anchor — either the prompt wording "
            "changed (update MAX_TURNS_DIGEST_PHRASES in evals/helpers.py) "
            "or the anchor drifted."
        )
        # Every phrase we flag must contain the shared anchor; this keeps
        # the helper honest about what it claims to detect.
        for phrase in MAX_TURNS_DIGEST_PHRASES:
            assert "fully finish" in phrase, (
                f"MAX_TURNS_DIGEST_PHRASES entry {phrase!r} does not "
                f"contain the 'fully finish' anchor — the helper would "
                f"flag unrelated replies."
            )


class TestAssertNotMaxTurnsDigest:
    def test_passes_on_real_reply(self):
        assert_not_max_turns_digest(
            "The weather in Paris is 14°C and partly cloudy.",
            context="weather",
        )

    def test_fails_on_digest_caveat(self):
        with pytest.raises(BaseException) as exc_info:
            assert_not_max_turns_digest(
                "I could not fully finish your request. I found the weather is 8°C.",
                context="single-weather-terminal",
            )
        assert "single-weather-terminal" in str(exc_info.value)

    def test_passes_on_empty(self):
        assert_not_max_turns_digest("", context="x")
        assert_not_max_turns_digest(None, context="x")
