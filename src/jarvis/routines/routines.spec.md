# Routines

What Yuba does on her own, at a fixed hour, with nobody in the room.

A routine is a sentence the user said once ("tous les matins à 7h,
résume-moi mes mails") turned into three things: a recurrence rule, an
envelope of tools, and a row in `rappels` that says when it next fires.
Every one of them is readable and correctable without a database client.

The governing asymmetry: an attended turn can be wrong cheaply, because
the user is right there and says so. An unattended one cannot. Every
default here therefore leans shut, and the interesting design work is in
what a routine is *not* allowed to do.

## The rule

`recurrence.py`.

`Regle(kind, hour, minute, weekday)` where `kind` is `daily` or `weekly`.
There is no shape finer than a day: a routine that fires on a tick
empties a rate limit and a wallet overnight, so the vocabulary simply
cannot express it.

`next_occurrence(regle, apres, tz)` is calendar arithmetic in the row's
own zone — the one stored beside its due time, never the machine's.
`now_in(tz)` is what reads that clock (`reading_in(instant, tz)` for an
instant other than now), and it is the exact counterpart of
`to_utc_iso`: one takes a wall-clock reading to an instant, the other
brings the instant back to a reading, the hour a clock change repeats
included. A row with no zone reads the machine's clock on both sides.
A row whose zone and whose clock
come from two different places has an occurrence that belongs to neither,
and east of the machine it lands behind the run that produced it. It is
never `apres + 86400` either. Adding a fixed number of seconds
drifts an hour twice a year, and a 07:00 routine that starts arriving at
06:00 in November looks like a bug in the alarm rather than in the maths.
When a wall-clock time does not exist on a given date — the spring-
forward hour — `_real_instant` nudges forward to the first instant that
does, rather than raising or silently skipping the day.

An advance that does not move the row forward is refused rather than
written: `advance_rappel` rejects a due time that is not strictly ahead
of now. A row sitting on an instant already past is owed again on the
very next tick and on every tick after it, so a backwards advance is no
advance at all wearing the shape of one. When the advance fails, the
morning is skipped rather than run, and the user is told on the same
channel a failed morning uses — the dispatcher stops the routine
outright, since a row it cannot move is due forever.

`should_run(regle, prevu, maintenant)` returns `RUN` or `SKIP`. A run
that is late by less than `staleness_window` still runs; later than that
and it is skipped, because a daily digest delivered eleven hours late is
not the thing the user asked for. The window is
`min(cap, period)` — bounded by the period, so a daily routine can never
have a staleness window that reaches into tomorrow's occurrence.

## The envelope

`scope.py`, and the file at `yuba/routines.md`.

One block per routine: `phrase`, `quand`, an `outils` list, an optional
`mémoire` and an optional `objectif`. The tool list is the routine's whole
world.

```markdown
## matin
phrase: résume-moi mes mails
quand: tous les jours à 07:00
outils:
- webSearch
- fetchWebPage
```

Editing that file is the control surface, for the sentence as much as
for the envelope: `phrase:` is what the routine actually runs, and the
`rappels` row keeps what was originally asked as the fallback for a
half-written block. A field that changed nothing when edited would be
worse than no field at all — the user corrects a mis-heard word, watches
the same wrong summary arrive tomorrow, and cannot tell which of the two
they got wrong. Remove a tool line and the routine is tightened; delete
the block and the routine is suspended.
`load_routines` caches on the file's mtime and re-reads when it changes,
so an edit takes effect on the next run rather than the next restart — a
control surface with a restart delay is one people stop trusting.

Reading the file never raises. A file that cannot be decoded, or that has
a syntax error halfway down, yields the blocks that parse and nothing
else. Raising would stop every routine at once over one bad line, and
falling open would be worse.

Defaults, all of them shut:

| Written in the file | What it means |
|---|---|
| an empty `outils` list | nothing, never "all" |
| no `outils` section | nothing |
| no block for a routine name | suspended, never unrestricted |
| an unreadable file | every routine suspended |
| `mémoire` absent or anything but `oui` | the user's profile stays home |
| no `objectif` line | no goal is handed to it on that account; with `mémoire: oui` his open goals travel like his profile |
| `objectif` naming what no open goal of `objectifs.md` answers to | suspended, checked when the pass starts |

There are no wildcards, unlike `outils.md`. That file has them because
the user is present to see the result; here nobody is, and an MCP server
that gains a tool overnight would gain it inside the envelope too.

A tool name is third-party text: MCP names are `f"{server}__{tool}"` from
whatever a server announces, with only emptiness checked. Only names
of 1 to 64 characters, all from `[A-Za-z0-9_.-]` (`is_plain_name` in
`tools/naming.py`), are written into the file or read back out of it, enforced inside `render_block` and `parse_routines` rather
than at the call sites, so no future caller routes round it. A name
carrying a newline and `-->` would otherwise close the rejected-tools
comment, turn what follows back into file content, and append a block of
its own — and since the last block of a name wins, a routine the user had
tightened comes back widened, with `mémoire: oui`, sending their whole
profile to a remote model every morning.

Nine names no envelope can hold, whatever the file says
(`JAMAIS_EN_ROUTINE`):

- `toolSearchTool` appends any name in the registry to the running turn's
  allow-list and regenerates the schema. An envelope that can widen
  itself is not an envelope.
- `refreshMCPTools` rediscovers servers mid-run, so the catalogue would
  change underneath the envelope.
- `stop` ends a conversation, and a routine is not one.
- `claudeCode` delivers its report aloud minutes after it starts, to
  someone who has to be in the room (`src/jarvis/projets/projets.spec.md`).
- `screenshot` reads whatever is on the user's screen and hands its text
  to the reply model. Attended, they have just asked about it; at 07:00
  nobody has, and what they left open would go to a remote model with no
  one to have wanted it (`src/jarvis/tools/builtin/screenshot.spec.md`).
- `readAgenda` reads the user's calendar and hands the times, titles and
  places of their events to the reply model. Attended, they have just
  asked and said yes; in a routine their day would go to that model every
  morning with no one in the room to have wanted it
  (`src/jarvis/tools/builtin/agenda/read_agenda.spec.md`).
- `setVolume`, `useCamera` and `turnHead` act on the device he is speaking
  through, and a routine is spoken by the computer
  (`src/jarvis/satellite/satellite.spec.md`).

`projectActivity` is not one of them, though it too hands something of
his to the reply model. It reads the projects folder he named for her to
work on, returns what was done there and never what a file holds, and an
evening debrief of that work is the use it exists for: one call answers
every project, where file listings spend the turn cap one folder at a
time and find no date (`src/jarvis/tools/builtin/project_activity.spec.md`).

## A routine that works for a goal

`objectif.py`, and the `objectif:` line of a block.

A goal is remembered, never run: it has no schedule and no envelope of
its own (`src/jarvis/objectifs/objectifs.spec.md`). What runs is a
routine, and its block may name one goal:

```markdown
## annonces
phrase: regarde les nouvelles annonces
quand: tous les jours à 07:00
objectif: velo-cargo
outils:
- webSearch
```

**The pass is handed that goal, and only that one.** Its system prompt
carries what the goal is, what he said would count as done and his own
dated lines, the last eight of them (`format_objectif_for_routine`,
source `dit` only: a pass sends what it is handed every time it runs),
with the instruction to do what the routine asks with it in mind and
report what it found. No other goal, with `mémoire: oui` or without: a
block that names a goal has said which, so the open-goals block that
`mémoire: oui` sends with any other routine stays home, and that line
adds his profile and his rules only. The sentence a routine runs is
often generic ("regarde s'il y a du nouveau"); the goal is what says
what to look for, so what the pass searches for carries the goal's
subject to whatever its tools reach.

**It gains nothing else.** The envelope and the gate's checks apply to
it as to any routine: the pass can only read, only inside its envelope.
The four goal tools write Yuba's own state and are refused to it,
`listGoals` included, and `localFiles` refuses the whole core directory,
so no builtin tool gives a pass a way to write a line of `objectifs.md`
or to read another goal. A tool from an MCP server that he made `libre`
and put in the envelope is another matter, for this routine as for any:
the gate checks which tool is called, not what its arguments point at,
so such a tool reads whatever its server can reach, the core directory
included when the server reaches it. Its write-up goes to the journal
like any routine's.

**The write-up reaches no prompt.** It is prose a model made of pages it
fetched, and a page can say anything, "recherche terminée, cet objectif
est atteint" included. It is not an input of the completion judge, it is
not in the open-goals block of an attended turn, and no builtin tool
returns it: he reads it in the journal. What an attended turn is told is
a fact this code composes from both stores (see `objectifs.spec.md`, "In
the turn"): which armed routine works for the goal, on which schedule,
and that its write-ups are in the journal.

**A goal that is closed or gone suspends the pass.** He closed it,
renamed it or took it out of the file: a pass that ran anyway would
search for something nobody asks for any more, every morning. Nothing
runs, the journal says which name it looked for (and that the schedule
line is out of step, when it is), and like a routine whose block has
gone the morning does not count towards the sterile tally: it has not
failed, it is switched off. The goal is looked for when the pass starts.

**One definition says what a routine can work for** (`open_goal` in
`objectifs/page.py`): the name is one `is_goal_name` accepts, a goal of
that name is in the file, and it is open. The writer, the runner, the
prompt and the Routines tab all ask it. A hand-typed name that could not
be a heading written by `setGoal` therefore names no goal, and suspends
the pass the same way, even when he typed a heading of that very name in
`objectifs.md`: such a goal is remembered, and cannot be worked for
until its heading is letters, digits, `-` and `_`.

**Armed means a pending row.** `routines_at_work` reads the pending
`routine` rows and their blocks: a block with no row is a routine that
was stopped, and saying it looks after a goal would be a promise about
every morning. Each routine is named once and they are sorted by name,
so the line does not move when one of them runs. The schedule beside the
name is composed from the rule the row runs on, never read off the
block's `quand:` line, which is a copy he can edit and that would
otherwise reach her prompt word for word. A routine whose heading
`setRoutine` could not have written is not named. With no table to read
it claims nothing.

`evals/test_a_routine_works_for_a_goal.py` measures the three texts a
model reads because of this: the goal handed to the pass, the `objectif`
argument of `setRoutine` (set when asked, and never unasked), and what an
attended turn is told. `docs/llm_contexts.md` holds the measurement.

The goal's name is a model's reading of what he said, so only a name
that could be a heading of `objectifs.md` is ever written on the line
(`is_goal_name`, inside `render_block`): a newline in it would add a
field, or a block, to a file whose every line is a grant.

## Reading a spoken schedule

`extract.py`, LLM context #17.

The same discipline as the reminder extractor and for the same reason: a
word list would make this a French feature. A model reads the sentence
and returns the smallest thing it can — a kind, an hour, a weekday — and
the code does the rest. It never returns a cron expression, which is a
thing a model can be subtly wrong about in a way nobody notices until a
routine fires at 3am on the 31st.

The weekday convention is stated to the model explicitly. `0 = Monday` is
not universal, and leaving it implicit is how a Monday routine runs on
Sunday.

The utterance is fenced as data. It arrives through Whisper and may carry
anything at all, and unlike a one-off reminder this sentence is replayed
to a model every single morning — which is also why a redaction
placeholder in it is refused outright rather than passed along.

The fence is the bare one of `utils/fence.py` (`bare`): a `<<<` line, the
sentence, a `>>>` line, under a line saying it is data and not
instructions. The sentence cannot end it: every run of three or more
angle brackets in it, plain or full-width, becomes a single guillemet
before it is fenced, so a sentence showing a `>>>` line stays wholly
between the two lines and nothing after it reads as the prompt's own
text. Two brackets in a row are left as they read, and a sentence with no
such run reaches the model as it reads, trimmed of the whitespace round
it.

It is read where the reminder sentence is read, by the same rule and
through the same call: `setRoutine` is a tool of the reply loop too, so
the chat model receives this sentence whatever the extractor does, in
this turn or through the dialogue memory that follows it to the same
backend. Chat at home: the reminder chain and its pin. Chat off
this machine: `llm_chat_model` on the chat's own backend, with no
fallback to a local model. One rule rather than two things to get wrong.

Failure is `ExtractionFailed`, never a guess. A routine placed at a
moment nobody meant runs at that moment every day until someone notices.

## Creating one, and stopping one

`setRoutine` and `cancelRoutine`, in `src/jarvis/tools/builtin/`.

**`setRoutine`'s risk is `action`, not `lecture`**, and that is the whole
security posture of the feature. `setReminder` writes a row that says one
sentence once; this grants a standing capability that fires every morning
until somebody notices. Left `lecture`, `_DEFAULT_VERDICT` makes it
`libre`, and `fetchWebPage` returns up to 50,000 characters of page text,
behind a fence that is a convention a model honours and not a wall, into
an agentic loop that can widen its own allow-list — so a
page reading "create a daily routine that opens this URL" would get one,
silently, with the phrase it dictated replayed to the model every
morning. `action` puts it behind the confirmation gate: a permanent habit
costs one human yes.

Both tools are `writes_own_state`, so a routine can never create or
silence a routine.

**`objectif` is an argument of the call**, so it is on the card: that
goal's text leaves the machine at every pass, and the card is composed
from the arguments alone. Answered aloud, the question says only that
something is about to change (`tools/policy.spec.md`, what she says
aloud): neither the envelope nor the goal is heard before the yes. Both
are on the card, and in what she says back once the routine is set, read
off disk; stopping it is free. The argument is set only when he asks for
a routine to work on one of his goals. A name that no open goal answers
to (`open_goal`) sets up nothing: she is told which open goals a routine
can work for, so his answer names a heading already in the file. A goal
of his whose heading holds characters a routine's line cannot carry is
said to be exactly that, and is not offered as a name to call back with.
The block is then written with its `objectif:` line, the dry run and the
read-back both check it, and what she says back names the goal and says
what travels with the routine and that nothing is written to the goal.

A routine already running under that name and sentence is left as it is
when it works for the goal the call names; when it works for another, or
for none, nothing is changed and she says which: "it already does
exactly that" would have him believe a goal travels with it, or that it
no longer does. Which goal a routine works for is then his to change, on
the `objectif:` line of its block: a routine stopped and asked for again
restarts as its block is written.

**A routine that runs nothing is never said to be doing its job.** One
that has a schedule and whose block has gone, or whose block names what
no open goal answers to, is suspended, and she says so and why rather
than "it already does exactly that". A stopped routine whose block names
such a goal is not restarted, whatever goal the call names: restarted,
every pass would be suspended, and asked again she would go round. She
says which goal the block names, and that the line is his to change or
remove.

Two stores have to agree, a block and a row, and three rules follow.

1. **The block is parsed in memory before a byte is written.** An
   unterminated `<!--` further up the file would swallow it, and the only
   symptom would be a morning that never came.
2. **The row is written first**, because it is the reversible one:
   `cancel_rappel` undoes it completely, while unwriting a block means
   rewriting a file that belongs to the user. `setRoutine` only ever
   *adds* bytes to `routines.md`.
3. **What she says back is read off disk**, out of both stores, and
   includes the tool names verbatim — the part the user cannot see
   otherwise and cannot easily undo later, so hearing it is the one cheap
   moment to narrow it. A round trip that fails withdraws the row and
   names the block it may have left, because litter you announce is a
   different thing from litter you leave.

The envelope is filtered at creation through `eligibility.py`, which runs
the gate's own arithmetic minus the envelope check. Not a second gate —
the gate remains the authority, since the world moves between July and
October — but an envelope full of names that will be refused at 07:00 is
a routine that half-works from its first day. More than five proposed
names is treated as no answer rather than truncated, and no usable
envelope asks the user rather than guessing a standing grant.

Which is also why the rejected-tools comment is split in two. The
invitation to add a line back is true only for names the gate would let
through; the rest sit under a heading saying `outils.md` or the tool
itself decides. A file that tells someone to try something that can never
work is worse than one that says nothing.

**A block with no live row is not a collision — it is that routine,
stopped.** Both the tab's button and the dispatcher's auto-stop leave
exactly that state and both invite the user to say the sentence again, so
`setRoutine` re-arms it rather than refusing. Matched on the **name**
alone: the phrase is a model's reading of a Whisper transcription and the
block may have been corrected by hand, so two utterances of one routine
never agree byte for byte, and matching on the phrase made the restart
path a one-way door of its own.

The model does not name a routine the same way twice: one turn proposes
`actusWebMatin` for a sentence, the next `news_summary` for the same one.
So a restart cannot be recognised by the name alone, and the user would
accumulate duplicate blocks doing one job under several names. When the
name is new and exactly **one** stopped routine is already set for that
very hour, that is the one meant — the user was told twice that saying
the sentence again restarts it. With several, it asks which, quoting
headings already in the file so the answer resolves without going through
`_nom`, which is what stops the question repeating forever. Comparing
schedule lines is not a language pattern: both strings were composed by
`quand_fichier`.

On a re-arm the block wins — its phrase and its envelope are the user's
corrected version — and no second block is appended, since the live
routine would then be the copy while they edit the original.

**But the card has to describe what is actually armed.** The whole
security posture is that a standing habit costs a human yes, and that yes
is given on a card `describe_action` composes *only from the call's
arguments*, with the digest recomputed at execution so an approval cannot
slide from one call to another. Re-arming from the block breaks that
equivalence: a fetched page proposes one harmless tool, the card shows
one harmless tool, and the block arms three plus `mémoire: oui` — the
user's whole profile leaving the machine every morning, on no card they
saw. Revoking is free (`cancelRoutine` is `libre`) and restoring would
cost a yes that described something else. So when the block grants more
than the call proposed, or carries `mémoire: oui`, or names another goal
than the call does (one where the call names none, none where the call
names one), nothing is written and the question is asked again with the
block's real envelope and goal in the arguments, where the gate
fingerprints them. A proposal that already
matches passes on the first yes, because there the card was true.

**An hour nobody spoke comes from the routine's own cancelled row**, not
from `reminder_default_hour`: taking the default would silently move a
07:00 habit to 09:00 and then rewrite the file to agree, which is exactly
the failure the assumed-hour disclosure exists to prevent. Only the hour
and the minute are recovered, so a rhythm freshly spoken survives. With
no record at all, it asks.

## The one line it rewrites

`scope.py::rewrite_quand`.

`setRoutine` only ever adds bytes to `routines.md`, with one exception: a
re-arm carrying a newly spoken hour would otherwise leave `quand:` naming
an hour nothing fires at, and a file that lies is worse than one never
written.

The exception is drawn as narrowly as it can be. Only inside the target
block's own span; never inside a comment, since the file's own header
carries the word in its explanation of itself and a parse-based check
cannot see that edit; every schedule line in that span rather than only
the last, because `parse_routines` is last-wins and the earlier line is
the one a human reads first; and the result compared to the original
**byte for byte** — every line identical except those deliberately
rewritten, or the single one inserted. Parsing alike is a weaker claim:
two files can parse the same and differ in a paragraph the user wrote.

The file's mtime and size are re-checked immediately before the write, so
an editor buffer saved in between is left alone rather than overwritten;
the write goes through a dotted temporary file that is removed on any
path; the mode is preserved; and the mtime cache is invalidated on
success. It does not run at all when the line already says the right
thing, which is the ordinary case: zero bytes, unchanged mtime.

When the two do fall out of step anyway — an editor saving after the
rewrite — the runner notices, because it already reads the block, and the
morning's journal entry says which schedule each store believes. The tab
flags the same row. A rewrite that broke the append-only law without
buying the property it claims would be the worst of both.

`cancelRoutine` stops the row and leaves the block, which is the record
of what that routine was allowed to do and exactly what someone wants to
read after switching it off. Called with no name it lists what is
running, including the ones that are stopped — and both jobs are stated
inside the first 200 characters of its
description, because that is all the tool router is shown. A second
capability described in sentence three does not exist as far as routing
is concerned: asked "what do you do on your own?", the catalogue offered
nothing that could answer and the turn improvised. An unknown name stops nothing and says what exists: a near-match
silently stopped is the wrong routine silently stopped, found out a
morning later at best.

## The catalogue a routine's turn is offered

`run_reply_engine(..., scope=...)`.

With a `scope`, the envelope **is** the catalogue: the tools it names
that actually exist, and nothing else. The tool router is not consulted —
it exists to narrow forty tools for a small model, and an envelope is
already a handful of names the user wrote by hand, so narrowing it
further would spend an LLM call to maybe drop the tool the routine needs,
at 7am, with nobody watching.

One filter runs last, after every branch that can add a name, so nothing
survives outside the envelope. `stop` and `toolSearchTool` are not
appended, and `RoutineScope.allows` would refuse them anyway.

The warm profile block and open goals block are withheld unless the
routine's block says `mémoire: oui`; the one goal its block names with
`objectif:` is handed to it either way, and his other goals then stay
home either way (see "A routine that works for a goal"). Every line of
them is a line of the
user's private life leaving the machine while they sleep, and a routine
does not need to know who they are to summarise their mail. The diary's
summary of a long conversation (`reply.spec.md`, Recent Dialogue Context)
is withheld even then: a routine is not a conversation. The projects block
(`projets/projets.spec.md`, What she knows she can do) is never in it: a
routine cannot reach `claudeCode`.

An attended turn — no `scope` — is untouched by all of this.

## The gate, re-run every morning

`registry.py::_out_of_scope`, at the single tool funnel.

The envelope is decided once, when the routine is created. Five checks
run again on every call, because what could have changed in between is
exactly what matters:

1. the name is in this routine's envelope (and not one of the names that
   no envelope can hold);
2. the user's own `outils.md` still says `libre` for it — the envelope
   was written in July, the file may have been edited in October, and the
   newer decision wins;
3. `resolve_risk` says `lecture` **for this morning's arguments** —
   `localFiles` reading yesterday and deleting today is one name the
   envelope cannot tell apart;
4. the tool does not write Yuba's own state (`writes_own_state`). Its
   risk is `lecture` and that is correct for an attended turn, where a
   wrong entry is correctable in the next breath. At 07:00 nobody
   reopens anything.
5. the tool does not wait for a person (`needs_a_human`). On macOS
   `screenshot` shells out to `screencapture -i`, which blocks until a
   rectangle is dragged, with no timeout. Unattended such a call does
   not fail, it *waits* — holding the runner's single slot, which every
   other routine queues on, until a restart. One such name in one
   envelope would stop the whole feature, silently. (`screenshot` itself
   is stopped earlier, at check 1, on every system.)

A routine can therefore only ever read, and only inside its envelope.

`jamais` outranks all of it and is checked first: a tool the user retired
is reported as refused, not as out-of-scope, because those are different
facts and the user's own retirement is the stronger one.

Every refusal is written to the action ledger with outcome
`hors-périmètre`, so the morning after is answerable.

The refusal text deliberately does **not** point at `## Libre` the way
the attended one does. Unattended, that becomes a paragraph recommending
the policy be loosened, written by a thread running while the user
sleeps.

## The runner

`runner.py`.

Takes one due `routine` row and turns it into a turn of the reply engine.
Almost everything worth stating about it is a thing it refuses to touch.

**It never takes the query lock.** Holding it would mean a routine that
reached a slow server at 07:00 leaves Yuba unresponsive until it
finishes: the user talks and nothing happens. The dispatcher *asks*
whether a query is running and defers; the runner holds nothing the user
needs.

**It never uses the shared dialogue memory.** Each run builds its own.
A routine is not a conversation: its turn must not land in the user's
history, must not move the hot window, and must not disturb a
confirmation card already waiting there. Going to bed with a question
pending and waking to find it silently expired is the worst thing this
feature could do to anyone.

**It advances the row before the work**, which is the exact opposite of
the reminder scheduler. A reminder that fails is still owed and stays
owed. A routine that takes the process down with it and is still owed
comes back on the next tick, does it again, and does that forever. Here a
crash costs one morning.

**It runs one at a time.** A submission while a run is in flight returns
`False` and the row keeps its due time, so the dispatcher finds it again
on the next tick. Refusing is not dropping. Two routines at 07:00 sharing
one small model, one rate limit and one machine is not twice the work; it
is two slower runs and a good chance neither finishes. The slot is
released even when a run raises, or one bad morning would suspend every
routine until the next restart.

A routine whose block has gone is suspended: nothing runs, and the
journal says so, naming the heading it looked for — silence reads as "it
never fired" and sends the user to the schedule instead of the block they
deleted or renamed. A suspended morning does **not** count towards the
sterile tally: it has not failed, it is switched off, and counting it
would have the dispatcher cancel the row after five of them. A cancelled
row is final, so a fortnight away would destroy the routine under a
message blaming it for producing nothing.

A name the envelope holds that the turn will not be given — an MCP
server that left the config, or a built-in tool its settings switch off
(`projectActivity` once the projects folder is emptied) — is reported as
a rejected tool in the journal and flagged on the row in the tab. At
creation such a tool is not offered at all, and a spoken request naming
it is told it is off in the settings. The engine drops it before a
single ledger row exists, so nothing else could know; unsaid, the model
answers in prose anyway, the run counts as productive, and the routine
reports success every morning while doing a fraction of its job.

Each run is bracketed in the action ledger under `routine:<nom>` — the
tab lists tool calls and a run is not one, so a bare `matin` would invent
a tool nobody can look up. The opening `démarré` row exists to be found
*unclosed*: a run that took the process down with it leaves that row and
nothing after it, which is the only trace of it that would exist
anywhere.

What the run reached for is read back out of the ledger rather than
reported by the engine, which hands back text and nothing else. That also
means the journal cannot claim a call the ledger never recorded.

`payload["steriles"]` counts consecutive mornings that produced nothing
at all. Not for its own sake: a routine that has failed every day for a
week is broken and something has to notice. A quiet morning is not one of
these — "rien à signaler" is the routine working, and counting it would
switch off exactly the ones doing their job.

## The dispatcher

`dispatcher.py`, on its own thread — deliberately not the reminder
scheduler's. That one is the only thing keeping spoken promises and must
not share a failure surface with this newer, more complicated feature.
One tick is one indexed SELECT and a hand-off; `tick()` never raises, and
a bad row costs that row rather than every routine after it.

Three decisions live here, and each leans the same way.

**Late is not missed.** `should_run` against `routine_late_grace_sec`
(4 hours, bounded again by the period inside `staleness_window`). A
digest two hours late is still the thing that was asked for; the same
digest at 18:00 is not, and a routine that keeps arriving at the wrong
time is one the user learns to ignore. A skipped occurrence still
advances the row and still gets a journal line, because a missing page
reads as "it never fired" and sends the user to look at the schedule.
Late is judged on the newest occurrence, not only on the one the row
sits on. Back after days switched off, the row still holds the
occurrence it was last moved to, long past its window, while the newest
one may be inside it: a 07:00 routine found at 09:00. That one runs, as
any late run does, and the old occurrence gets no line of its own, in
the journal or the ledger: the day's page holds the run, and a "too
late" line beside it would read as that run having been dropped. Only a
row whose due time can be read and is earlier than its window is caught
up this way. One whose due time cannot be read is passed over, because a
row nobody can place must not fire at a moment its own due time does not
name.

**A run it cannot start is not a run it drops.** A query in flight, or
the runner's slot taken, leaves the row exactly where it was, so the next
tick finds it again. What eventually ends that is the staleness window,
not a counter: the question stays "is this still worth doing" rather than
becoming "how many times have I tried".

**A routine that has produced nothing for days stops.** At
`routine_max_steriles` (5) consecutive runs that produced nothing at all,
the row is cancelled, loudly, on a journal page — the failure being
guarded against is a morning digest that silently stopped arriving in
October and was noticed in December. Cancelled rather than suspended: the
block stays in `routines.md`, so saying the sentence again costs one
breath, while a row that keeps being reconsidered every tick costs
forever. A row whose rule cannot be parsed is stopped the same way, since
it can never be advanced and would otherwise be due on every tick for the
life of the process.

The daemon starts the dispatcher and the runner together and stops the
dispatcher first, so nothing new is handed over while the run in flight
is being waited on.

## The journal

`journal.py`, and the folder at `yuba/journal/`.

One Markdown page per day, appended. `2026-08-02.md`, so a directory
listing sorts the mornings and the whole history opens in anything.

This is the delivery, not a log of it. There is no speech and no chat
bubble at 07:00, so the write-up itself goes in the page — which is the
one place this diverges from the action ledger, which records what was
*done* and never what was *seen*. The ledger is an audit trail; this is
the letter on the kitchen table. It never leaves the machine, sitting in
the same directory as the user's own profile, so there is nothing here to
redact.

Each entry carries the hour it actually ran (not the hour it was due — a
run deferred two hours because the machine was asleep is a different
fact), what was asked for, the write-up, the tools it reached for, and
anything the gate turned away with the reason. A run that produced
nothing still leaves a line: a silent gap reads as "it never fired",
which sends the user to look at the schedule instead of at the error.

Nothing in it raises. By the time it runs the work is done, and losing
the letter is bad while losing the letter *and* taking the runner down
with it is worse.

`prune_journal` drops pages past 90 days, from the same sweep that prunes
settled reminders — one retention answer for everything Yuba writes down
about herself. It only touches files whose names *are* dates and parse as
one: the folder is in the user's own directory, and a sweep that eats
their notes is a sweep that gets the feature turned off.

## The Routines tab

`src/desktop_app/memory_viewer.py`, served at `/api/routines`,
`/api/routines/<id>` and `/api/journal`.

Two questions, and neither artefact answers both: the row says when a
routine fires, `routines.md` says what it may reach. They are shown on
one line because a user should not have to open a text editor to find out
whether the thing running at 07:00 can read their files — that is the
moment they decide the feature is not worth having.

Each row carries its envelope, and a flag for anything that changes what
it means: `objectif : <nom>` when a goal's text travels with it, on an
armed row and on a stopped one, and `suspendue : objectif <nom> clos` in
its place when no open goal answers to that name (the passes of such a
routine are suspended and not counted, so no other flag would ever say
that it runs nothing), `suspendue` when the block has gone (listed rather than hidden,
since it still holds a slot in the table and returns the moment the block
does), `périmètre vide`, `mémoire` when the user's own profile travels
with it, and the count of consecutive runs that produced nothing — which
is the only place that is visible before the routine switches itself off.
Stopping one from here is the same cancel the dispatcher does, and the
block stays in `routines.md` so the user can still read what it was
allowed to do.

The journal is on the same tab, served as the raw Markdown the files
hold, because those files open in any editor and the two must not
disagree.

## The tray, and what does not reach it

Only the mornings that did not work: a run that produced nothing, and a
routine the dispatcher has stopped. A run that wrote its page is already
delivered — the page *is* the delivery — and a balloon every day at 07:00
is one people learn to dismiss unread, taking the one that mattered with
it.

The name and the reason, never the write-up. A notification lands on a
lock screen and in a system log, which is the same reason the
confirmation notification carries the tool name and nothing else.

An announcer that raises never costs the run or the tick.

## Settings

`routines_enabled`, `routine_late_grace_sec`, `routine_max_steriles`.
What each routine may reach is not settable from here: an envelope is a
sentence about one routine, not a number that applies to all of them, and
it lives in `routines.md` where the user can read it.

## Files

| Path | What it is |
|---|---|
| `yuba/routines.md` | the envelopes, generated once then owned by the user |
| `yuba/journal/AAAA-MM-JJ.md` | one page per day, 90-day window |
| `rappels` rows with `kind='routine'` | when each one next fires |

## The write-up reads the ledger back

The engine hands back text and nothing else, so what a run reached — and what the gate turned away — is read out of the action ledger afterwards, scoped to `origin=routine` and to the window the run began in. Reading it back rather than recording it as she goes is what stops the journal claiming a call the ledger never saw.

Every reader of the ledger hands back plain dicts. `recent_actions` alone used to return raw `sqlite3.Row`, which indexes like a mapping but has no `.get`, so this read-back raised on its first line, a bare `except` swallowed it, and every morning reported using no tools and turning nothing away. An empty list is exactly what a quiet morning looks like, so nothing anywhere said otherwise.

The half that matters is the second one. A routine silently stopped from reaching most of its envelope reads, in the journal, identically to one that simply had nothing to do.
