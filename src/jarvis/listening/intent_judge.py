"""LLM-based intent judge for voice assistant.

Receives full context (transcript buffer, TTS history, state) and makes
informed decisions about whether speech is directed at the assistant and
what the actual query is. Routes through ``jarvis.llm.get_auxiliary_backend``
so a bare judge-model tag on a remote provider runs on local Ollama,
unless it is the provider's own chat model.
"""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, List

from ..debug import debug_log
from ..llm import get_auxiliary_backend
from ..llm.ollama import at_least_server_keep_alive
from .transcript_buffer import TranscriptSegment
from .wake_detection import aliases_as_her_name


DEFAULT_OLLAMA_KEEP_ALIVE = "30m"
LOW_POWER_OLLAMA_KEEP_ALIVE = "1m"

# How much of her reply the judge is shown, wherever it is shown.
HER_REPLY_SHOWN_CHARS = 200


def her_reply_as_shown(text: str) -> str:
    """Her reply as the judge is shown it: its first
    `HER_REPLY_SHOWN_CHARS` characters once each run of spaces and line
    breaks is one space, with an ellipsis when there is more. They are
    counted on that one line, the line the judge reads (`_in_quotes`
    writes it), so a reply spread over many lines is not shown less of."""
    text = " ".join(text.split())
    return text[:HER_REPLY_SHOWN_CHARS] + ("..." if len(text) > HER_REPLY_SHOWN_CHARS else "")


def _in_quotes(text: str) -> str:
    """*text* in quotes as the judge's prompt shows words heard or said, on
    one line: each run of spaces and line breaks is one space, and it is
    written as a JSON string is written (a quote inside as `\\"`, a
    backslash as `\\\\`), every letter of any script as it is. Left as
    heard, a line break would open a line of the transcript nobody said and
    a quote would close the words early, and what follows either would
    stand where a mark such as "(CURRENT - JUDGE THIS)" stands."""
    return json.dumps(" ".join(text.split()), ensure_ascii=False)


def _is_low_power_mode_enabled(cfg: Any) -> bool:
    """Return True only when Settings.low_power_mode is explicitly enabled."""
    if cfg is None:
        return False
    return getattr(cfg, "low_power_mode", False) is True


def _ollama_keep_alive_for_power_mode(cfg: Any) -> str:
    """Return the Ollama residency duration for the active power mode.

    Brief in low-power mode, where the user asked for less. Otherwise 30
    minutes, or the residency the Ollama server is set to when that one is
    longer: a request that names a residency replaces the server's.
    """
    if _is_low_power_mode_enabled(cfg):
        return LOW_POWER_OLLAMA_KEEP_ALIVE
    return at_least_server_keep_alive(DEFAULT_OLLAMA_KEEP_ALIVE)


def warm_up_chat_model(cfg, model: str, timeout: float) -> bool:
    """Page ``model`` into the active backend's resident memory.

    Thin wrapper over :meth:`LLMBackend.warm_up` so callers don't need to
    construct a backend just to ask for a warmup. Returns whatever the
    backend's warmup result: on a remote provider, whether one minimal
    request to it succeeded.
    """
    if not model:
        return False
    try:
        ok = get_auxiliary_backend(cfg, model).warm_up(
            model,
            timeout_sec=timeout,
            keep_alive=_ollama_keep_alive_for_power_mode(cfg),
        )
    except Exception as e:
        debug_log(f"warmup error (model={model}): {e}", "voice")
        return False
    debug_log(
        f"warmup {'ok' if ok else 'failed'} (model={model})",
        "voice",
    )
    return ok


def _extract_json_objects(text: str) -> list[str]:
    """Return all balanced `{...}` objects found in `text`.

    Walks character-by-character tracking brace depth while respecting string
    literals and escapes. Handles markdown code fences and values containing
    braces — cases a simple regex cannot. Unbalanced objects are skipped.
    """
    candidates: list[str] = []
    search_from = 0
    while True:
        start = text.find("{", search_from)
        if start == -1:
            break
        depth = 0
        in_string = False
        escape = False
        end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end == -1:
            # Unbalanced from this `{` — skip it and keep scanning for a
            # later complete object.
            search_from = start + 1
            continue
        candidates.append(text[start:end])
        search_from = end
    return candidates


def _extract_json_object(text: str, last: bool = False) -> str:
    """Return a balanced `{...}` object in `text`, or "" if none.

    Returns the first balanced object by default, or the last when ``last=True``.
    """
    candidates = _extract_json_objects(text)
    if not candidates:
        return ""
    return candidates[-1] if last else candidates[0]


# The fields the listener acts on in a verdict that says she is spoken to.
# The judge writes them before its reasoning, which nothing acts on in such
# a verdict, so it is acted on once they are written.
_DECISION_FIELDS = ("directed", "query", "stop", "confidence")

# Where the reasoning starts: its key standing as a key, after the object's
# opening brace or a comma. Inside a string value its quotes are escaped,
# so a query that mentions it never matches.
_REASONING_KEY = re.compile(r'[{,]\s*"reasoning"\s*:')

# How long past its own timeout the judge waits on a backend that has not
# answered. A buffered call ends at the timeout; a streamed one is bounded
# per read, so a stream that keeps trickling would not end on its own.
_PAST_THE_TIMEOUT_SECONDS = 2.0


class _AnswerAsWritten:
    """The judge's answer, read as the backend writes it.

    ``ready`` is set when a directed verdict is decided (``early``), or when
    the call is over, however it ended (``response`` or ``error``). The
    verdict is read once, when the reasoning's key is written: what comes
    before it is closed into an object and parsed, and kept when it holds
    every decision field and says she is spoken to. Anything else waits for
    the whole answer.
    """

    def __init__(self, decide: Callable[[str], Optional["IntentJudgment"]]):
        self._decide = decide
        self._parts: List[str] = []
        self._read = False
        self.early: Optional["IntentJudgment"] = None
        self.response: Any = None
        self.error: Optional[BaseException] = None
        self.ready = threading.Event()

    def on_token(self, text: str) -> None:
        self._parts.append(text)
        if self._read:
            return
        written = "".join(self._parts)
        start = written.find("{")
        if start < 0:
            return
        key = _REASONING_KEY.search(written, start)
        if key is None:
            return
        self._read = True
        verdict = self._decide(written[start:key.start()] + "}")
        if verdict is not None and verdict.directed:
            self.early = verdict
            self.ready.set()


@dataclass
class IntentJudgment:
    """Result of intent judgment."""

    directed: bool           # Is this speech directed at the assistant?
    query: str               # Extracted query (cleaned of filler, echo, pre-wake-word)
    stop: bool               # Is this a stop command?
    confidence: str          # "high", "medium", or "low"
    reasoning: str           # Brief explanation for debugging; empty on a
                             # directed verdict taken before its reasoning
    noise: bool = False      # Not speech at all: text Whisper made out of silence
    aside: bool = False      # Words a person said to someone else, not to her
    raw_response: str = ""   # Raw LLM response for debugging


@dataclass
class IntentJudgeConfig:
    """Configuration for the intent judge.

    ``cfg`` is the Jarvis Settings object (or any duck-type with the same
    LLM provider attributes); the judge dispatches every chat call through
    ``get_auxiliary_backend(cfg, model)``. ``model`` carries the per-call
    model name (typically ``cfg.intent_judge_model``).
    """

    assistant_name: str = "Jarvis"
    aliases: list = field(default_factory=list)
    model: str = "gemma4:e2b"
    cfg: Any = None
    timeout_sec: float = 15.0
    thinking: bool = False


class IntentJudge:
    """LLM-based intent classification and query extraction.

    This judge receives full context about the conversation and makes
    intelligent decisions about:
    1. Whether speech is directed at the assistant
    2. What the actual query is (excluding echo, pre-wake-word chatter, filler)
    3. Whether this is a stop command
    4. Whether the current segment is not speech at all (text Whisper made
       out of silence)

    Uses a small model (gemma4) for better accuracy compared to
    the simpler intent_validator.
    """

    SYSTEM_PROMPT_TEMPLATE = '''You are the intent judge for voice assistant "{name}".

Two modes:

WAKE WORD MODE:
- Extract complete query from segment containing "{name}" — may be a question, plain declarative statement (e.g. "{name} I just ate a burger", "{name} I'm tired"), or command/imperative (e.g. "set a timer", "remind me to...", "play music"). All are valid directed queries; never mark a wake-worded segment "not directed" just because it's a statement rather than a question/command.
- Him calling {name}: her name with nothing to answer, alone or beside a word that calls her ("hey {name}", "yeah {name}", "ok {name}"), however Whisper spelled that word and whatever Whisper invented before it, is directed=true. If he asked a question just before and nothing answered it, re-issue it as the query. Otherwise query="": his question comes next. Never directed=false because the call gives nothing to answer.
- CRITICAL: The wake word "{name}" is addressed TO the assistant, never part of the query content. Remove every occurrence of "{name}" from the extracted query, whether it appears at the start, end, or middle of the sentence — including when it sits next to a named entity (e.g. "movie called Possessor Jarvis" → the film is "Possessor", not "Possessor Jarvis"). Exception: keep "{name}" only if the user is literally talking ABOUT the assistant as a subject ("tell me about Jarvis") rather than addressing it.
- If current segment contains a vague ref ("that", "it", "this", "they") OR a topic-less question whose answer needs a subject not in the current segment ("what do you think", "how much does it cost", "what's the price", "is it worth it", "when did it come out", "what do you recommend") — NAME the topic from earlier segments inside the query string. Do NOT output the vague/open form literally.
- When earlier segments cover multiple unrelated topics, pick the one whose subject fits the question's grammar (e.g. "what's the price" -> a purchasable thing, not a sports game). Ignore unrelated threads.
- Example: "I made carbonara" + "Jarvis find recipe for that" -> "find recipe for carbonara"
- Example: "the weather will be nice tomorrow" + "Jarvis what do you think" -> "what do you think about the weather tomorrow"
- Example: "the new iPhone is cool" + "Jarvis how much does it cost" -> "how much does the iPhone cost"
- Example: "the AirPods sound great" + "Jarvis how much do they cost" -> "how much do the AirPods cost". NOT "how much do they cost" — pronoun MUST be replaced with the named topic in the output query even if you resolved it correctly in your reasoning.
- Example: "did you catch the ball game" + "the new iPhone is out" + "I want the pro model" + "Jarvis what's the price" -> "what's the price of the iPhone pro model". NOT "what's the price of the pro model" (which pro model? ambiguous) — always prepend the brand/parent from earlier segments.
- If standalone imperative command ("answer that", "respond to that", "reply to that", "address that", "answer my question", "go ahead and answer") NOT a question -> re-issue prior question
  Variants: "answered that", "answers that", "answering that" = same imperative (Whisper tense errors)
  Exception: If segment has BOTH imperative + new question -> new question wins
  This rule ONLY applies to imperatives that explicitly reference a prior thing ("that", "my question", "answer"). Self-contained imperatives with open subjects ("say something", "tell me a joke", "tell me anything", "give me advice", "surprise me") are valid queries — pass them through literally, do NOT treat them as vague or as needing a prior question.
- Query must be answerable alone (without the transcript). When resolving to a sub-item ("pro model", "the red one"), also include the parent noun/brand from earlier segments — "pro model" alone is not self-contained; "iPhone pro model" is.

HOT WINDOW MODE (no wake word needed):
- User IS DIRECTED (directed=true) — always, unless the current segment is not speech (see NOT SPEECH) or is said to someone else (see TO SOMEONE ELSE). This overrides any "topic-less question" heuristic above; follow-ups like "tell me more" are directed in hot window.
- Extract from segments WITHOUT "(during TTS)" marker
- Question, statement, greeting, thanks or compliment to {name}: all valid, all directed

ECHO / MARKER RULES:
- "(during TTS)" = echo of assistant -> skip, never extract
- "(CURRENT - JUDGE THIS)" = segment to judge now
- Use earlier segments to resolve references only, not as query source

TRANSCRIPT NOISE:
- Segments come from Whisper ASR and may contain mishearings: wrong homophones (to/too/two), tense slips (answered/answer), substituted similar-sounding words, fused word boundaries ("ever ist" for "Everest"), or short nonsense fillers. None of this changes the rules above — it is a reminder that a segment looking malformed or off-topic is often noise to skip past, not a topic to anchor on.
- When such a segment sits between a real question and an imperative wake-word call, treat it as noise and still re-issue the original question (see the Mount Everest + chatter + "answer that" example below).
- Within the extracted query string, fix obvious ASR slips quietly (tense, fused words, homophones) so the query is answerable; do NOT rewrite content or change the user's intent.

NOT SPEECH:
- Whisper invents text out of silence, breath or room noise: mostly the closing lines of videos and subtitle credits ("thanks for watching", "see you in the next video", "subtitles by ...", a lone "thank you"), in any language, often one nobody in the transcript is speaking.
- When the CURRENT segment is such an invention rather than words someone said -> noise=true, directed=false, query="". This holds in hot window mode too: the follow-up rule is about the user, and this is not the user.
- Whisper never invents "{name}": a CURRENT segment that says "{name}" is speech, never noise, even right after an invention and even when its other words are misheard.
- Words a person said are never noise, however short, thankful, off-topic or oddly phrased. When in doubt, noise=false.

TO SOMEONE ELSE:
- The user is not always alone: other people can be in the room, on a call with him, or watching him on a live stream, and he talks to them too.
- When the CURRENT segment is plainly said to one of them and not to {name} (he calls that person by name, answers them, or talks to them about {name}) -> aside=true, directed=false, query="". This holds in hot window mode too: the follow-up rule is about what he says to {name}.
- A follow-up that addresses nobody else is to {name}, and so is a request to {name} that mentions another person ("tell Sam I am running late"). When in doubt, aside=false.

STOP DETECTION:
- "stop", "quiet" (standalone or short command) -> directed=true, stop=true, query=""

NOT DIRECTED:
- No wake word AND not hot window -> directed=false
- Wake word used only as a narrative mention ("I told my friend about {name}") -> directed=false

Output JSON only:
{{"directed": true/false, "query": "...", "stop": true/false, "noise": true/false, "aside": true/false, "confidence": "high/medium/low", "reasoning": "brief"}}

Examples:
- "Jarvis what time is it" -> {{"directed": true, "query": "what time is it", "stop": false, "confidence": "high", "reasoning": "wake word + question"}}
- "what do you know about the movie called Possessor Jarvis" -> {{"directed": true, "query": "what do you know about the movie called Possessor", "stop": false, "confidence": "high", "reasoning": "wake word at end; entity is Possessor, not Possessor Jarvis"}}
- "I just ate a big Mac Jarvis" -> {{"directed": true, "query": "I just ate a big Mac", "stop": false, "confidence": "high", "reasoning": "wake word at end; 'Mac' is part of the brand name 'Big Mac', not a compound surname with Jarvis"}}
- "hey Jarvis what's the weather in London" -> {{"directed": true, "query": "what's the weather in London", "stop": false, "confidence": "high", "reasoning": "wake word removed from mid-sentence position"}}
- "Jarvis say something please" -> {{"directed": true, "query": "say something please", "stop": false, "confidence": "high", "reasoning": "self-contained imperative"}}
- "Jarvis tell me a joke" -> {{"directed": true, "query": "tell me a joke", "stop": false, "confidence": "high", "reasoning": "self-contained imperative"}}
- "yeah Jarvis" -> {{"directed": true, "query": "", "stop": false, "confidence": "high", "reasoning": "he is calling the assistant; his question comes next"}}
- Previous "dinosaurs are cool" + Current "Jarvis what do you think about that" -> {{"directed": true, "query": "what do you think about dinosaurs being cool", "stop": false, "confidence": "high", "reasoning": "resolved 'that' to dinosaurs"}}
- Previous "How's the weather?" + Current "Jarvis answer that" -> {{"directed": true, "query": "how is the weather", "stop": false, "confidence": "high", "reasoning": "imperative -> re-issue prior question"}}
- Previous "How tall is Mount Everest" + Noise "some unrelated chatter" + Current "Jarvis answer that" -> {{"directed": true, "query": "how tall is Mount Everest", "stop": false, "confidence": "high", "reasoning": "imperative -> re-issue prior QUESTION; ignore the chatter segment, re-issue the original question even when noise sits between"}}
- Previous "What's the capital of Portugal" + Current "Jarvis go ahead and answer" -> {{"directed": true, "query": "what is the capital of Portugal", "stop": false, "confidence": "high", "reasoning": "multi-word imperative ('go ahead and answer') is the same pattern as 'answer that' -> re-issue prior question; do NOT pass the imperative through literally"}}
- Hot window, user says "I think absurdism is better" -> {{"directed": true, "query": "I think absurdism is better", "stop": false, "confidence": "high", "reasoning": "user statement in hot window"}}
- Hot window after an English reply, Current "Sottotitoli creati dalla comunità Amara.org" -> {{"directed": false, "query": "", "stop": false, "noise": true, "confidence": "high", "reasoning": "subtitle credit Whisper made out of silence, not speech"}}
- Hot window, Current "Hold on Maya, I'm nearly done here" -> {{"directed": false, "query": "", "stop": false, "aside": true, "confidence": "high", "reasoning": "said to Maya, someone else in the room, not to the assistant"}}
- "(during TTS)" segments only -> {{"directed": false, "query": "", "stop": false, "confidence": "high", "reasoning": "only echo"}}
- "stop" -> {{"directed": true, "query": "", "stop": true, "confidence": "high", "reasoning": "stop command"}}
- No wake word, not hot window -> {{"directed": false, "query": "", "stop": false, "confidence": "high", "reasoning": "no wake word"}}'''

    def __init__(self, config: Optional[IntentJudgeConfig] = None):
        """Initialize the intent judge.

        Args:
            config: Configuration for the judge
        """
        self.config = config or IntentJudgeConfig()
        self._last_error_time: float = 0.0
        self._error_cooldown: float = 30.0
        self._last_failure_reason: str = ""

    @property
    def last_failure_reason(self) -> str:
        """Human-readable reason the most recent judge() call failed, if any."""
        return self._last_failure_reason

    @property
    def available(self) -> bool:
        """Check if intent judge is available."""
        if time.time() - self._last_error_time < self._error_cooldown:
            return False
        return True

    def _build_system_prompt(self) -> str:
        """Build the system prompt with configuration."""
        return self.SYSTEM_PROMPT_TEMPLATE.format(name=self.config.assistant_name)

    def _normalize_aliases(self, text: str) -> str:
        """Show each wake-word alias in *text* as the primary assistant name.

        Aliases are Whisper mishearings of the wake word (e.g. "Jervis",
        "Jaivis"). Without normalisation the small judge model sees "Jervis"
        in the transcript, doesn't know it refers to {name}, and may decide
        the user is addressing a different person. An alias is shown as her
        name exactly where `names_her` finds it (`aliases_as_her_name`), so
        the judge reads her name wherever the listener counts it as his call.
        An empty wake word leaves no name to show, and *text* stays as heard.
        """
        return aliases_as_her_name(text, self.config.aliases, self.config.assistant_name)

    def _build_user_prompt(
        self,
        segments: List[TranscriptSegment],
        wake_timestamp: Optional[float],
        last_tts_text: str,
        last_tts_finish_time: float,
        in_hot_window: bool,
        current_text: str = "",
    ) -> str:
        """Build the user prompt with full context.

        Args:
            segments: Recent transcript segments
            wake_timestamp: When wake word was detected (None if hot window)
            last_tts_text: What TTS last said
            last_tts_finish_time: When TTS finished
            in_hot_window: Whether we're in hot window mode
            current_text: The words of the utterance judged: every segment with these
                words, case and surrounding spaces aside, is marked as the one to
                judge, and shown even when processed

        Returns:
            Formatted prompt for the LLM
        """
        lines = ["Transcript:"]

        # Find the segment matching current_text (normalise for comparison)
        current_text_lower = current_text.lower().strip() if current_text else ""

        for seg in segments:
            # A processed segment (TranscriptSegment.processed) is left out, so the
            # judge cannot restate it as a new query. The segment judged is found by
            # its words alone: when he says the same words again within the buffer's
            # span, the earlier, processed segment is shown too, with the same mark.
            is_current_segment = current_text_lower and seg.text.lower().strip() == current_text_lower
            if seg.processed and not is_current_segment:
                continue

            ts = seg.format_timestamp()
            markers = []

            if seg.is_during_tts:
                markers.append("during TTS")
            if wake_timestamp and seg.start_time <= wake_timestamp <= seg.end_time:
                markers.append("WAKE WORD DETECTED")
            # Mark the current segment being judged (match by text content)
            if is_current_segment:
                markers.append("CURRENT - JUDGE THIS")

            marker_str = f" ({', '.join(markers)})" if markers else ""
            display_text = self._normalize_aliases(seg.text)
            lines.append(f'[{ts}]{marker_str} {_in_quotes(display_text)}')

        if not segments:
            lines.append("(no speech)")

        lines.append("")

        # Wake word info
        if in_hot_window:
            lines.append("Mode: HOT WINDOW (listening for follow-up, no wake word needed)")
        elif wake_timestamp:
            from datetime import datetime
            wake_ts_str = datetime.fromtimestamp(wake_timestamp).strftime('%H:%M:%S.%f')[:-3]
            lines.append(f"Wake word detected at: {wake_ts_str}")
        else:
            lines.append("Mode: WAKE WORD (waiting for wake word)")

        # TTS info
        lines.append("")
        if last_tts_text:
            from datetime import datetime
            tts_ts_str = datetime.fromtimestamp(last_tts_finish_time).strftime('%H:%M:%S') if last_tts_finish_time > 0 else "unknown"
            lines.append(f'Last TTS output: {_in_quotes(her_reply_as_shown(last_tts_text))}')
            lines.append(f"TTS finished at: {tts_ts_str}")
        else:
            lines.append("Last TTS: None")

        return "\n".join(lines)

    def _parse_response(self, response_text: str) -> Optional[IntentJudgment]:
        """Parse the LLM response into a judgment.

        Args:
            response_text: Raw response from the LLM

        Returns:
            IntentJudgment or None if parsing failed
        """
        # Locate the outermost JSON object by brace-matching. This handles
        # markdown code fences and JSON whose string values contain braces,
        # which a flat brace-free regex would miss.
        json_text = _extract_json_object(response_text)
        if not json_text:
            debug_log(f"intent judge: no JSON found in response: {response_text[:100]}", "voice")
            return None

        try:
            data = json.loads(json_text)
            if not isinstance(data, dict) or "directed" not in data:
                return None

            def _parse_bool(val: Any, default: bool = False) -> bool:
                if isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    v = val.strip().lower()
                    if v in ("true", "1", "yes"):
                        return True
                    if v in ("false", "0", "no"):
                        return False
                return default

            # Alias normalisation also applies to the output query: the judge
            # occasionally echoes a misheard wake word back verbatim ("Chavis"
            # stayed in the transcript, judge emitted it in the query), which
            # then leaks into the reply engine's memory search and prompts.
            raw_query = str(data.get("query", "")).strip()
            normalized_query = self._normalize_aliases(raw_query)

            return IntentJudgment(
                directed=_parse_bool(data.get("directed"), default=False),
                query=normalized_query,
                stop=_parse_bool(data.get("stop"), default=False),
                confidence=str(data.get("confidence", "low")).lower(),
                reasoning=str(data.get("reasoning", "")),
                noise=_parse_bool(data.get("noise"), default=False),
                aside=_parse_bool(data.get("aside"), default=False),
                raw_response=response_text,
            )
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            debug_log(f"intent judge: failed to parse response: {e}", "voice")
            return None

    def _decided_verdict(self, head: str) -> Optional[IntentJudgment]:
        """The verdict in ``head``, the answer written up to its reasoning
        and closed, when every decision field is in it; None otherwise."""
        try:
            data = json.loads(head)
        except ValueError:
            return None
        if not isinstance(data, dict) or any(k not in data for k in _DECISION_FIELDS):
            return None
        return self._parse_response(head)

    @staticmethod
    def _log_verdict(judgment: IntentJudgment, how: str = "") -> None:
        direction = "✅ DIRECTED" if judgment.directed else "❌ NOT DIRECTED"
        stop_str = " [STOP]" if judgment.stop else ""
        query_str = f" → \"{judgment.query}\"" if judgment.query else ""
        debug_log(
            f"🧠 Intent judge: {direction} ({judgment.confidence}){stop_str}{query_str}{how}",
            "voice"
        )

    def warm_up(self) -> bool:
        """Page the configured judge model into the active backend."""
        return warm_up_chat_model(
            self.config.cfg,
            self.config.model,
            timeout=max(self.config.timeout_sec, 60.0),
        )

    def judge(
        self,
        segments: List[TranscriptSegment],
        wake_timestamp: Optional[float] = None,
        last_tts_text: str = "",
        last_tts_finish_time: float = 0.0,
        in_hot_window: bool = False,
        current_text: str = "",
    ) -> Optional[IntentJudgment]:
        """Judge whether speech is directed at assistant and extract query.

        Args:
            segments: Recent transcript segments
            wake_timestamp: When wake word was detected (None if hot window/text-based)
            last_tts_text: What TTS last said (for echo detection)
            last_tts_finish_time: When TTS finished
            in_hot_window: Whether we're in hot window mode
            current_text: The words of the utterance judged: every segment with these
                words, case and surrounding spaces aside, is marked as the one to
                judge, and shown even when processed

        Returns:
            IntentJudgment or None if judgment failed
        """
        if not self.available:
            return None

        if not segments:
            return None

        try:
            system_prompt = self._build_system_prompt()
            user_prompt = self._build_user_prompt(
                segments,
                wake_timestamp,
                last_tts_text,
                last_tts_finish_time,
                in_hot_window,
                current_text,
            )

            # Log input
            mode = "hot_window" if in_hot_window else "wake_word"
            transcript_preview = "; ".join(s.text[:30] for s in segments[-3:])
            debug_log(f"🧠 Intent judge [{mode}]: \"{transcript_preview}...\"", "voice")

            # Voice sessions can have long quiet stretches; the Ollama
            # ``keep_alive`` keeps the judge model resident between
            # engagements so we don't pay the cold-reload tax on each one.
            # ``num_ctx: 8192`` covers a ~2k-token system prompt plus up to
            # ~2 minutes of multi-speaker transcript without truncating the
            # prompt tail. Both knobs are silently dropped on backends
            # without an unloading concept (OpenAI-compatible servers).
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            backend = get_auxiliary_backend(self.config.cfg, self.config.model)
            answer = _AnswerAsWritten(self._decided_verdict)

            # The answer is streamed on a thread of its own, so a directed
            # verdict is acted on while the model is still writing its
            # reasoning. A backend that does not stream answers whole, and
            # the verdict is read then.
            def call() -> None:
                try:
                    answer.response = backend.chat(
                        self.config.model,
                        messages,
                        timeout_sec=self.config.timeout_sec,
                        extra_options={
                            "temperature": 0.0,
                            # Reasoning models count thinking tokens against
                            # this cap, so 1500 tokens covers reasoning plus
                            # the JSON answer. The judge stops waiting for a
                            # slow or runaway generation at
                            # ``intent_judge_timeout_sec`` plus a grace.
                            "max_tokens": 1500,
                            "num_ctx": 8192,
                            "keep_alive": _ollama_keep_alive_for_power_mode(
                                self.config.cfg
                            ),
                        },
                        thinking=self.config.thinking,
                        on_token=answer.on_token,
                    )
                except Exception as e:
                    answer.error = e
                finally:
                    answer.ready.set()
                if answer.early is not None:
                    # The verdict was acted on before its reasoning was
                    # written; the log gets it once the answer is whole,
                    # and says so if the whole answer reads otherwise.
                    resp = answer.response
                    message = resp.get("message") if isinstance(resp, dict) else None
                    content = message.get("content") if isinstance(message, dict) else None
                    later = (self._parse_response(content)
                             if isinstance(content, str) and content else None)
                    if later is None:
                        debug_log("   Reasoning: none, the whole answer did not come or did not parse", "voice")
                    else:
                        debug_log(f"   Reasoning: {later.reasoning}", "voice")
                        differ = [f for f in _DECISION_FIELDS
                                  if getattr(later, f) != getattr(answer.early, f)]
                        if differ:
                            debug_log(f"   The whole answer reads otherwise on {differ}", "voice")

            threading.Thread(target=call, name="intent-judge", daemon=True).start()
            if not answer.ready.wait(self.config.timeout_sec + _PAST_THE_TIMEOUT_SECONDS):
                # No answer past the timeout the backend was given. Like a
                # timeout, it does not back off.
                self._last_failure_reason = "no response from backend"
                debug_log(f"intent judge: {self._last_failure_reason} "
                          f"after {self.config.timeout_sec:.0f}s", "voice")
                return None

            if answer.early is not None:
                self._last_failure_reason = ""
                self._log_verdict(answer.early, ", decided before its reasoning")
                return answer.early

            if answer.error is not None:
                e = answer.error
                self._last_failure_reason = f"request error: {type(e).__name__}"
                debug_log(f"intent judge: {self._last_failure_reason}", "voice")
                self._last_error_time = time.time()
                return None

            resp = answer.response
            if not isinstance(resp, dict):
                # ``chat()`` returns ``None`` on transient HTTP errors and
                # timeouts. Don't back off — voice is high-turn and a single
                # 503 must not kill the next 30s of intent judging.
                self._last_failure_reason = "no response from backend"
                debug_log(f"intent judge: {self._last_failure_reason}", "voice")
                return None

            message = resp.get("message")
            response_text = ""
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    response_text = content

            judgment = self._parse_response(response_text)

            # Reasoning models (e.g. Qwen3.5 / Gemma 4 e2b on LM Studio)
            # put their thinking in ``reasoning_content`` and the answer in
            # ``content`` — but the shared token cap can truncate ``content``
            # mid-JSON (or leave it empty) when the thinking runs long. The
            # model usually ends its thinking with the full JSON answer, so
            # recover it from the reasoning text when content did not parse.
            # We iterate candidates in reverse so trailing notes or bracket
            # checks don't shadow an earlier complete judgment object.
            if judgment is None and isinstance(message, dict):
                reasoning = message.get("reasoning_content")
                if isinstance(reasoning, str):
                    for candidate in reversed(_extract_json_objects(reasoning)):
                        recovered = self._parse_response(candidate)
                        if recovered is not None:
                            judgment = recovered
                            response_text = candidate
                            break

            if judgment is None and not response_text:
                # Ollama's /api/generate returned ``response``; chat() shape
                # surfaces content under ``message.content``. Some adapters
                # may still expose a top-level ``response`` field — accept
                # it as a fallback rather than reject the call.
                fallback = resp.get("response")
                if isinstance(fallback, str):
                    response_text = fallback
                    judgment = self._parse_response(response_text)

            if judgment:
                self._last_failure_reason = ""
                self._log_verdict(judgment)
                debug_log(f"   Reasoning: {judgment.reasoning}", "voice")
            else:
                self._last_failure_reason = f"unparseable response: {response_text[:80]}"
                debug_log(f"🧠 Intent judge: failed to parse: {response_text[:100]}", "voice")

            return judgment

        except Exception as e:
            self._last_failure_reason = f"error: {type(e).__name__}"
            debug_log(f"intent judge: {self._last_failure_reason}", "voice")
            return None


def create_intent_judge(cfg) -> IntentJudge:
    """Build an :class:`IntentJudge` bound to the Jarvis settings.

    The judge dispatches every chat call through
    ``get_auxiliary_backend(cfg, model)``, so the active provider
    (Ollama / OpenAI-compatible / Anthropic) handles the wire shape automatically.
    """
    config = IntentJudgeConfig(
        assistant_name=str(getattr(cfg, "wake_word", "jarvis")).capitalize(),
        aliases=list(getattr(cfg, "wake_aliases", [])),
        model=str(getattr(cfg, "intent_judge_model", "gemma4:e2b")),
        cfg=cfg,
        timeout_sec=float(getattr(cfg, "intent_judge_timeout_sec", 10.0)),
        thinking=bool(getattr(cfg, "intent_judge_thinking_enabled", False)),
    )
    return IntentJudge(config)


def heard_as_shown(text: str, cfg) -> str:
    """What was heard as the judge built from *cfg* is shown it: her aliases
    written as her name, as they are in the query it returns. It reads the
    settings the listener's judge is built from (`create_intent_judge`),
    not the judge object the listener holds."""
    return create_intent_judge(cfg)._normalize_aliases(text)
