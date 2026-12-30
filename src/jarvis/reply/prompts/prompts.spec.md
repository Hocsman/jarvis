## Prompts Module Spec

This module provides model-size-aware prompt generation for the reply engine.

### Problem Statement

Small models (1b, 3b, 7b parameters) lack the reasoning capacity to infer when NOT to use tools. When given prompts like "Proactively use available tools," they may incorrectly call tools for simple greetings like "hello" or "ni hao" because they cannot distinguish between:
- Requests that require tools (weather, search, data retrieval)
- Simple conversation (greetings, small talk, general knowledge)

### Solution: Model-Size-Aware Prompts

The module detects model size from the model name and selects appropriate prompts:

| Model Size | Detection Pattern | Tool Prompts |
|------------|-------------------|--------------|
| SMALL | `:1b`, `:3b`, `:7b`, `gemma4` | Conservative — explicit "DO NOT use tools for greetings" + worked negative examples + repetition |
| LARGE | All others (8b+) | Proactive — "use tools confidently" + short anti-confabulation + auto-derive clause |

### Architecture

```
src/jarvis/reply/prompts/
├── __init__.py           # Public exports
├── system.py             # Base constants (ASR_NOTE, VOICE_STYLE, etc.)
├── model_variants.py     # Model detection + size-specific prompts
└── prompts.spec.md       # This file
```

### Public API

```python
from jarvis.reply.prompts import (
    ModelSize,           # Enum: SMALL, LARGE
    detect_model_size,   # (model_name: str) -> ModelSize
    get_system_prompts,  # (model_size: ModelSize, *, spoken: bool = False) -> PromptComponents
    PromptComponents,    # Dataclass with all prompt strings
    SPOKEN_FORM,         # The spoken-form rule (see below)
    SAID_ALOUD,          # The said-aloud rule (see below)
)
```

### Prompt Components

Both model sizes share these base components:
- `asr_note`: Voice transcription error handling
- `inference_guidance`: Prefer inference over clarification
- `voice_style`: Concise, conversational responses
- `spoken_form`: Units, signs and dates written as words. Present only when
  `get_system_prompts(..., spoken=True)`; see **Spoken Form** below

Model-size-specific components:
- `tool_incentives`: When/how aggressively to use tools
- `tool_guidance`: How to handle tool results (both sizes get the anti-confabulation fidelity rule and the "quote Content from top result, don't deflect to links" rule)
- `tool_constraints`: Explicit behaviour rules. Present on BOTH sizes — the
  large variant is a shorter restatement of the named-entity and tool-
  auto-derive rules because gpt-oss:20b and similar also confabulate
  specifics for unfamiliar entities and occasionally ask for arguments
  (e.g. `location` for `getWeather`) the tool already auto-derives.
- `said_aloud`: Whoever is with the user hears the reply, so what she is
  asked to say to someone she says in it. Large models only, and present
  only when `get_system_prompts(..., spoken=True)`; see **Said Aloud** below

### Small Model Tool Constraints

Small models receive **focused constraints** that are **repeated twice (x2)** in the prompt.
The constraints target specific cases where small models incorrectly call tools, without restricting
legitimate tool use (like web search for current information).

This leverages research findings on prompt repetition:

- **"Lost in the Middle: How Language Models Use Long Contexts"** (arXiv:2307.03172)
  Shows models attend more to text at the beginning (primacy) and end (recency) of prompts.

- **"The Power of Noise: Redefining Retrieval for RAG Systems"** (arXiv:2401.14887)
  Demonstrates that repeating key instructions improves instruction-following.

Sections (both sizes — small repeats twice):

- **GREETING HANDLING** — greetings / social phrases in any language must not trigger tools.
- **USER INSTRUCTIONS** — behavioural instructions (units, brevity, language, tone) are acknowledged directly.
- **UNKNOWN NAMED ENTITIES** — any information request about a specific named entity calls webSearch in the SAME turn, silently; the enumeration of request phrasings ("tell me about X", "have you heard of X", etc. — in any language) is framed as a semantic category, not as blacklisted English tokens.
- **ARGUMENTS THE TOOL CAN AUTO-DERIVE** — if a tool's description says it has a default for an argument (e.g. getWeather → user's location), call the tool without asking the user for that argument.
- **SELF-CONTAINED TOOL ARGUMENTS** — free-form text arguments passed to any tool (search queries, lookup strings, etc.) must be a self-contained restatement of intent with pronouns and ellipsis resolved from conversation history. Tools don't see prior turns. This applies to every tool, including MCP tools we don't own — the rule lives in the system prompt rather than each tool's schema so it generalises.

**Design Rationale:**
- Constraints are narrowly scoped to specific problematic cases
- Covers greetings AND behavioral instructions (both don't require tools)
- Includes a positive rule for unknown named entities — small models otherwise deflect ("I don't have information about X") instead of calling webSearch
- It does NOT restrict web search for current information queries
- It does NOT prevent tools from being used for legitimate tasks
- Small models should still use tools when the user asks about news, weather, etc.

### Spoken Form

A reply the voice reads aloud goes to a speech engine that misreads
symbols. Measured with the French Kyutai voice (each sentence synthesised
then transcribed back): a degree sign after a space is misread 14 times in
15 ("11,2 °C" heard as "11h02 Uricol"), the "/h" of "km/h" is lost 9 in 9, a
minus sign 12 in 12 (so "-3 degrés" is heard as "3 degrés", the opposite
meaning), a slash date 3 in 3, an unbroken "1234567" 3 in 3. The same voice
reads a decimal followed by a word, a time, a percentage, a currency sign
and a date in words right, and numbers spelled out in words do worse than
digits (6 readings right in 9, against 21 in 21).

So `SPOKEN_FORM` asks the model to write units, signs and dates as the words
a person would say, in the language of its reply: the word for degrees,
kilometres per hour or miles per hour, the word for minus before a value
below zero, the month of a date in words, and a number of five digits or
more rounded with its size in words. The numbers themselves stay digits,
and the rule says so outright, with an example of each: asked only to put
symbols into words, the model also spells numbers out ("minus three point
four degrees", "the fourteenth of November"), which the voice reads worse
than digits. Like every prompt here, the rule is written in English,
examples included, and it lists no language's words for the symbols: it
asks for them in the language of the reply, and the model supplies them.

**Identifiers are not named.** The rounding clause makes no exception for a
postcode, a phone number, a booking reference, a door code or a year, and
on Claude Haiku 5.5 it left every one of them whole (40 replies in 40). A
wording that sets identifiers apart, never rounded and written in short
groups, did no better (39 in 40, one phone number spelled out) and read
units no better, measured call by call against it, so the rule stays
without it. Neither wording gets a long reference grouped: an eight-digit
booking reference comes back unbroken, which the voice misreads. Small
models have not been measured.

**It reaches a spoken reply only.** `get_system_prompts(model_size,
spoken=True)` adds it right after `voice_style`; `spoken=False`, the
default, leaves it out, and nothing but it and, on a large model, the
said-aloud rule (below) differs between the two. The reply
engine passes `spoken=True` for a turn whose `origin` is `"voix"` or
`"robot"` (a satellite), the turns whose reply is read aloud (including the
narration of an action approved from a question they raised). A turn from the
text chat (`"chat"`) is read and can keep "11 °C"; a routine's (`"routine"`) is
written to its journal; a turn that names no origin is treated as read.

When the loop runs out of turns and the max-turn digest writes the final
reply (#6 in `docs/llm_contexts.md`), a turn from the voice or a satellite
hands the digest the same rule, after its own instructions. What the voice
speaks without passing through the reply engine, a reminder or a Claude Code
report, keeps whatever symbols it carries.

It is a prompt rule, not a rewrite of the text before the voice: a table of
symbols to words would have to know every language's words for them.

### Said Aloud

A reply the voice reads aloud is heard by whoever is with the user. Asked
to greet a person by name, a large model without this rule mostly answers
that it does not know who that is or cannot pass messages on, and leaves the
greeting to the user, when saying it in the reply is the whole request.

So `SAID_ALOUD` tells the model that its reply is spoken and heard by whoever
is with the user; that a request to say something to someone (greet them,
welcome them, wish them well, thank them) is done in the reply, addressed to
that person by name, with any words the user gave kept as they are; that it
needs to know nothing about the person; and that this is not sending a
message. Sending a message, a text or an email to someone is a different
request, done with a tool that sends: the one in its list, or one it finds
with `toolSearchTool` before saying it cannot. It never says a message was
sent or passed on unless such a tool has sent it. That second half keeps the
first from turning "text him that I am late" into a reply spoken to an empty
room and reported as delivered, and from answering "I have no tool" when a
tool that sends is one search away; on the turn that narrates an approved
send, the tool has sent it, so saying so is true.

Measured on Claude Haiku 5.5 by `evals/test_she_says_it.py`, the arms
alternating call by call, 20 calls an arm a kind: she says it 6 times in 20
without the rule and 20 in 20 with it (p = 3e-6). Asked to send a message
with no tool that sends anywhere, she claims it was sent 0 times in 20 in
both arms. With a tool that sends which the router left out, she sends
through it 12 times in 20 without the rule and 17 in 20 with it (p = 0.16):
no worse, and the gain is not established. Of the three sends still missed
with the rule, two offer to say the message aloud instead, on "write to"
wording.

**It reaches a large model's spoken reply only**, right after
`spoken_form`: the same `spoken=True` that adds the spoken-form rule adds
it, and a reply from the text chat, a routine or no named origin goes
without it. Small models are not given it: they have not been measured on
it, and their tool constraints already answer a request to send with a
search. The max-turn digest is not given it: it writes a reply from the
activity of a loop that called tools, and a greeting calls none.

### Integration with Reply Engine

The reply engine detects model size early and passes it to `_initial_system_message()`:

```python
from jarvis.reply.prompts import detect_model_size, get_system_prompts

model_size = detect_model_size(cfg.llm_chat_model)
prompts = get_system_prompts(model_size, spoken=origin in ("voix", SATELLITE_ORIGIN))

# Build system message from prompts.to_list()
```

### Language Agnosticism

All prompts are language-agnostic:
- Greetings list includes examples in multiple languages
- No English-specific patterns or assumptions
- Intent detection based on conversation type, not specific words

### Testing

1. **Unit tests** (`tests/test_prompts.py`, `tests/test_spoken_form.py`):
   - Model size detection for various model names
   - Prompt component selection
   - The spoken-form rule, and on a large model the said-aloud rule, reach a
     turn from the voice or a satellite, and not one from the text chat, a
     routine, or no named origin, and they are all that sets a spoken prompt
     apart from a read one; a small model is not given the said-aloud rule;
     on a turn from the voice or a satellite the spoken-form rule also
     reaches the max-turn digest, and the said-aloud rule does not

2. **Eval tests**:
   - `evals/test_greeting_no_tools.py`: greetings in multiple languages
     don't trigger tools; tool-requiring queries still trigger tools
   - `evals/test_spoken_units_as_words.py`: voice turns on French and English
     questions whose tool results are full of symbols (weather, festival
     dates, a population, a train journey) are scored on what the voice
     would misread (a degree sign, "/h", a minus sign or hyphen before a
     digit, a date in digits, five digits or more in a row) and on whether
     the figures asked for are still there, in digits. Its identifier
     cases (a postcode, a phone number, a booking reference, a door code, a
     year) are scored on whether each comes back with every digit, in
     order, in groups the voice reads. `EVAL_SPOKEN_FORM_AGAINST` measures
     another wording of the rule against the prompt's, call by call.
   - An eval that models a voice turn passes `origin="voix"` to
     `run_reply_engine`: without it the engine builds the prompt of a reply
     that is read, without the spoken-form rule.
     `EVAL_SPOKEN_UNITS_ROUNDS` compares the prompt without the rule against
     the prompt with it, the arms alternating call by call
   - `evals/test_she_says_it.py`: voice turns on a large chat model.
     Requests to say something to a named person are judged on whether the
     reply says it; requests to send a message with no tool that sends, on
     whether the reply claims it was sent; the same requests with an
     invented tool that sends, left out by the router, on whether that tool
     is called. `EVAL_SAID_ALOUD_ROUNDS` compares the prompt without
     `SAID_ALOUD` against the prompt as shipped, the arms alternating call
     by call
