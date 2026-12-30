# Speaking Before the Sentence Is Finished

## Why

Writing a three-sentence answer takes several seconds, where a person
would already be talking. So she speaks each sentence as it closes, while
the model writes the next.

The cost is not the model. A turn makes four cloud round-trips before she
opens her mouth (intent judge, memory keywords, tool router, chat model),
and only the last is the chat model. But the largest single block is the
one after all of them: waiting for the final token before the first word.
Speaking each sentence as it closes reclaims the whole generation time,
and it is the only lever that changes how the exchange *feels* rather
than how long it takes.

`on_token` runs from `run_reply_engine` through `chat_with_messages` to the
backend. The listener and a satellite's session each hand the engine a
callback that cuts the deltas into sentences (`SentenceStreamer`) and speaks
them.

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

A sentence closes on terminal punctuation: on a full-width mark (`。`, `！`,
`？`) by itself, on `.`, `!`, `?` or `…` when whitespace follows, since those
also stand in decimals, abbreviations and initials. The rule does not
privilege a script, and it is orthographic, not lexical — no word list, no
language detection.

A chunk is spoken when it closes **and** carries enough to be worth a
synthesis call; below that it waits for the next one. Decimals,
abbreviations and ellipses will occasionally split a sentence early. That
is acceptable: a slightly clipped prosody costs less than the silence it
replaces, and the text reaching the user is unchanged.

If the stream ends with an unterminated tail, that tail is spoken as-is, unless
the turn ends on no reply (see "A turn that ends on no reply still ends").

Nothing follows the last sentence of a reply, nor the only one of a short
reply, so it is not spoken while the reply is generated, unless a full-width
mark or a line end closes it: the listener's reply thread speaks it as the tail
once the engine returns. The latency journal relies on this
(`jarvis/latency.spec.md`): the first sound of a short reply arrives after the
engine returned.

The tail is found in one way, on the computer and on a satellite
(`satellite/satellite.spec.md`) alike, by `unsaid`. The sentences said while
the model was writing and the text the streamer had not closed are together
all it wrote, and the reply is the end of that. So what is left of the reply is
what was not closed: all of it, when none of it was said. A sentence written
before a tool call is no part of the reply and takes nothing from it, even when
it ends in the words of the answer: "Paris." is still said after "Let me check
whether it is Lyon or Paris.". Spaces are not compared: paragraphs, or
full-width sentences with nothing between them, leave the same tail as
sentences one space apart.

The code may return something else than what was streamed, such as the question
that asks for an approval, or the text of a JSON object. The longest beginning
of that reply which the sentences said end with then counts as heard. When
there is none, all of it is said: words heard twice cost less than words lost.

A question that his spoken yes would settle is said whole whatever was said
before it, on the computer and on a satellite, since that yes is worth what he
heard. Words are compared as the model wrote them, which is not always what her
voice says: a link that spells the question is read as "a page under" its site.

## What must not change

**One reply is still one turn.** The completion callback that opens the
hot window fires once, after the last chunk — not per sentence.
Firing per sentence would open the window mid-reply and invite her own
next sentence in as a follow-up. On the computer it goes with the
end-of-reply marker queued behind the reply (`tts.spec.md`), and each chunk
has a callback of its own that says he heard it. The window opens when he
heard the last chunk that holds a letter or a digit, or the last one when none
does: her voice may make no sound of the mark that closes
`« Avec plaisir ! »`.

**A reply her voice cannot say still ends.** A voice that will not load, or
makes no audio, reports nothing of what it was given, but it reaches the
marker behind it. When he did not hear the last words of the reply, the reply
is over without a hot window, and it does not count as said: a reminder stays
owed (`reminders/reminders.spec.md`). The published state goes back to what
goes on (`jarvis/state.spec.md`).

**A turn that ends on no reply still ends.** She may have said a sentence of it
by then: a model can write a goodbye before it calls the `stop` tool. No window
opens, since the conversation is over, but her speech has an end. The
end-of-reply marker goes behind what she said, and its callback records that
end and takes the published state back to idle (`jarvis/state.spec.md`). A
sentence not closed by then is not said: a text written before a tool call is
no reply.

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

**A tool-calling turn speaks nothing, as far as its backend can tell.** A
model may write a sentence before a tool call; that text is not the answer.
The Anthropic backend, whose models often write one, holds text back while a
tool call can still follow (`src/jarvis/llm/llm.spec.md`, Anthropic,
"Streaming"). The OpenAI-compatible backend streams content as it comes, so
such a sentence can be spoken: ahead of the answer, or run into its first
sentence when no space follows it. The answer is still said whole.

## Failure

When the backend does not stream, nothing is said while the reply is being
written, and all of it is left to say: that costs a wait, not words. A
sentence her voice took and could not synthesise costs that sentence, on the
computer as on a satellite. One the computer's voice would not take (its
`speak` raises) is still part of what is left, and the sentences around it may
then be heard twice.

When the reply engine fails a turn he asked by voice on the computer, its
provider out of reach say, she says the sentence of a turn that has no answer
(`NO_ANSWER_REPLY`, `reply/reply.spec.md`, "Without an Answer"), and it goes
the way a reply goes: in the voice of the turn's language, added to the echo
reference behind what she had said of the turn, and with the completion
callback that opens the hot window, so he can ask again without her name. A
failure that follows another opens none (`listening/listening.spec.md`, "A turn
the engine fails is answered with an apology"). It is no part of the reply that
failed, so what she had said takes nothing from it. Nor is it the turn's reply:
its sound is not the turn's first (`jarvis/latency.spec.md`). A turn he stopped
says nothing of its failure. A satellite shows an alert instead
(`satellite/satellite.spec.md`, "When it fails").

## Testing

- A three-sentence reply is spoken as three chunks, in order.
- The echo reference after the third chunk contains all three sentences,
  and an echo of the first is still recognised.
- The floor of the voice proof is the one read when the first chunk was
  queued: later chunks, queued while the microphone hears her, leave it
  alone, and his soft answer right after her last word still counts as a
  voice, while her own words coming back as she stops are still set aside
  as hers. A new reply reads it again.
- The hot window opens once, after the last chunk, even when that chunk is
  a closing mark alone.
- A reply whose last words her voice could not say, on any of the engines,
  opens no hot window and leaves her idle.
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
- The apology for a turn the engine failed is said whole, in the voice of the
  turn's language, whatever was said before it. It is known as hers when it
  comes back through the microphone, and a hot window follows it as it follows
  a reply, unless the turn before failed too.
- After a turn that ends on no reply, once what she said of it is over, she is
  shown idle and no hot window opens.
- On the computer and on a satellite, a question that his spoken yes would
  settle is said whole, even after a text that spells it.
- A sentence the computer's voice would not take while the reply was being
  written is still said.
- The control: a backend without streaming still produces a spoken reply.
