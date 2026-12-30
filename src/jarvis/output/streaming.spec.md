# Speaking Before the Sentence Is Finished

## Why

She writes the whole reply, then starts speaking it. On a three-sentence
answer that is several seconds of silence where a person would already
be talking — and the complaint that prompted this was exactly that: an
exchange that should feel like one with another person.

The cost is not the model. A turn makes four cloud round-trips before she
opens her mouth (intent judge, memory keywords, tool router, chat model),
and only the last is the chat model. But the largest single block is the
one after all of them: waiting for the final token before the first word.
Speaking each sentence as it closes reclaims the whole generation time,
and it is the only lever that changes how the exchange *feels* rather
than how long it takes.

The plumbing exists. `on_token` runs from `run_reply_engine` through
`chat_with_messages` to the backend. Nothing consumes it on the voice
path.

## The constraint that shapes everything

**Echo detection compares what the microphone hears against the last
thing she said, and it must keep seeing the whole reply.**

`EchoDetector.track_tts_start(text)` *replaces* `_last_tts_text`. Speaking
sentence by sentence through the existing call would leave it holding
only the last sentence, and every guard downstream reads it:

- the fuzzy `partial_ratio` safety net,
- the intent judge, which receives it as context,
- `_carries_speech_she_did_not_say`, which decides whether to override an
  echo verdict, whether a stripped remainder is speech, and, through
  `_not_her_echo`, which transcripts the judge is shown "(during TTS)" and
  which no hot-window override takes, with a verdict or without one. The
  word test it reads longer words with (`her_word`) also tells which words
  of a hot-window utterance are hers when the listener asks whether a wake
  word in it can only be his,
- `carries_a_word_she_did_not_say` and `picks_her_words_out`
  (`echo_detection.py`), which stand in for it, through `_not_her_echo`,
  while a question she asked before acting waits for his spoken answer:
  they read her order as well as her words, against her reply as she said
  it (`her_reply_as_said`, which joins a streamed reply's sentences the same
  way, its case kept), and then also tell the fuzzy safety net that his
  short answer taking up her question's words is not her reply coming back
  (`listening.spec.md`, "During TTS" and "Hot Window Mode"),
- the cut of her sentences at the edges of an utterance heard in her time
  (`listening.spec.md`, "Her sentences at the edges of what he said"): a
  sentence coming back while a later one plays is found in the reply.

An echo of sentence one, arriving while sentence three is being spoken,
would be compared against sentence three, match nothing, and be taken for
the user. She would start answering her own earlier sentences — the exact
failure fixed on 2026-08-16, reintroduced by the feature.

So `_last_tts_text` accumulates across the sentences of one reply and
resets when a new reply begins. The reference text is the reply, never
the chunk.

What is recorded when she starts speaking is recorded once, at her first
sentence, and kept for the rest of the reply: the start of her speech,
from which echo windows are timed, and the floor of the voice proof
(`listening/listening.spec.md`, "Overriding an echo verdict takes positive
evidence"). The floor is the room's quiet level, which the listener reads
from what the microphone hears while neither the thinking tune nor her
voice plays: the first sentence is queued while the tune still plays,
and the floor is still the room's. A later sentence is queued while she
speaks, when the room has been heard at most between her sentences, so
the reply keeps the floor it began with.

## Segmentation

A sentence closes on terminal punctuation followed by whitespace or end
of text: `.`, `!`, `?`, `…`, and their full-width counterparts `。`,
`！`, `？` so the rule does not privilege a script. Punctuation is
orthographic, not lexical — no word list, no language detection.

A chunk is spoken when it closes **and** carries enough to be worth a
synthesis call; below that it waits for the next one. Decimals,
abbreviations and ellipses will occasionally split a sentence early. That
is acceptable: a slightly clipped prosody costs less than the silence it
replaces, and the text reaching the user is unchanged.

If the stream ends with an unterminated tail, that tail is spoken as-is.

A sentence closes only when something follows its punctuation, so the last
sentence of a reply, and the only one of a short reply, is not spoken while
the reply is generated: the listener's reply thread speaks it as the tail
once the engine returns. The latency journal relies on this (`jarvis/latency.spec.md`): the
first sound of a short reply arrives after the engine returned.

The tail is found by the words, on the computer and on a satellite
(`satellite/satellite.spec.md`) alike. The sentences said while the reply is
being written are kept, and `unsaid` takes off the reply its longest beginning
that they end with, spaces aside: paragraphs, or full-width sentences with
nothing between them, leave the same tail as sentences one space apart. A
sentence written before a tool call is no part of the reply, and takes nothing
from it. When no beginning of the reply has been said, all of it is: words
heard twice cost less than words lost. A reply the code writes in place of the
model's, such as the question that asks for an approval, is said whole for
that reason.

## What must not change

**One reply is still one turn.** The completion callback that opens the
hot window fires once, when the last chunk finishes — not per sentence.
Firing per sentence would open the window mid-reply and invite her own
next sentence in as a follow-up.

**Interruption still stops everything.** `stop` mid-reply drops the
queued chunks as well as the one playing, and cancels what has not been
synthesised yet. The reply may still be being written when she is
stopped: nothing it streams afterwards is said, and neither is its tail.

**One reply is spoken in one voice.** The language the user was heard in
is read when the query is handed to the reply thread, and every chunk, the tail and the
end-of-reply marker carries that same language to the engine (see
`tts.spec.md`, "Which voice"). A transcript of something else landing
mid-reply moves the detected language, and must not move the voice of the
sentences still to come: a reply that changes voice halfway reads as two
speakers.

**The printed reply is unchanged.** What appears in the transcript and
what is stored in dialogue memory is the whole text, assembled, exactly
as today. Streaming is a delivery detail; it must not become a difference
in what was said.

**A tool-calling turn speaks nothing.** Only the final prose is spoken.
A model may write a sentence before a tool call; that text is not the
answer. The Anthropic backend, whose models often write one, holds text
back while a tool call can still follow (`src/jarvis/llm/llm.spec.md`,
Anthropic, "Streaming"). The OpenAI-compatible backend streams content as
it comes: such a sentence is then spoken ahead of the answer, which is
still said whole.

## Failure

Fails back, not open. If the backend does not stream, or streaming raises
mid-reply, the reply is spoken whole by the existing path — the current
behaviour is the fallback, so the worst case is today's latency rather
than a lost answer.

## Testing

- A three-sentence reply is spoken as three chunks, in order.
- The echo reference after the third chunk contains all three sentences,
  and an echo of the first is still recognised.
- The floor of the voice proof is the one read when the first chunk was
  queued: later chunks, queued while the microphone hears her, leave it
  alone, and his soft answer right after her last word still counts as a
  voice, while her own words coming back as she stops are still set aside
  as hers. A new reply reads it again.
- The hot window opens once, after the last chunk.
- A stop during chunk one leaves chunks two and three unspoken.
- Every chunk and the tail of a reply carry the same language, even when
  another language is heard while it is being spoken.
- The assembled text equals the non-streamed text, character for
  character.
- On the computer and on a satellite, nothing of the reply is lost or said
  twice, whether or not something else was said before it and however its
  sentences are spaced.
- What she said of a reply that was stopped, or that failed, takes nothing
  from what she says next.
- A sentence her voice refused while the reply was being written is still
  said.
- The control: a backend without streaming still produces a spoken reply.
