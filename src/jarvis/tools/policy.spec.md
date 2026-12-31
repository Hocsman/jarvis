# 🚪 Tool policy — what the assistant may do, and what it must ask about

Yuba can search the web, read files, and drive whatever MCP servers the user has installed. Some of those calls look at the world and some change it, and a fork whose whole premise is an assistant that acts needs the difference to be a decision the user makes rather than one the model improvises.

Implemented in [policy.py](policy.py), enforced in [registry.py](registry.py), recorded in [db.py](../memory/db.py), shown in the desktop app's **Activity** tab.

The asymmetry behind every default here: refusing a harmless tool costs a turn, allowing a destructive one costs something that may not come back.

## Risk: what a tool does to the world

| Risk | Meaning | Examples |
|------|---------|----------|
| `lecture` | Looks, changes nothing outside Yuba's own store (`setVolume` and `turnHead` are the exceptions below) | `webSearch`, `getWeather`, `getTime`, `remember`, `forget` |
| `action` | Changes something recoverable, or takes something of the user's life to the reply model (his screen, his room, his days; `projectActivity` is the exception below) | `refreshMCPTools`, `screenshot`, `useCamera`, `readAgenda`, an MCP tool with neither hint |
| `destructif` | Changes something that may not come back | `localFiles` writing or deleting, anything unclassified |

`screenshot` changes nothing and is `action` all the same. A `lecture` looks at the world; this one looks at him: the text of whatever he has open, handed to the reply model, which with a remote one cannot be taken back. Asked about by default, and answerable aloud (`builtin/screenshot.spec.md`). `readAgenda` is `action` for the same reason: it changes nothing, and what it hands to the reply model is his days (`builtin/agenda/read_agenda.spec.md`). So is `useCamera`, and more so: what it hands over is a picture of his home, not text (`satellite/satellite.spec.md`, "What she sees"). Run unasked, any turn could take one, one that has just read a page included.

`projectActivity` hands something of his to the reply model too, and is `lecture`. What it reads is the projects folder he named for her to work on, and what it returns is what was done there (commit titles, the names of files not committed, their dates), never what a file holds. A debrief of that work at the hour he chose is what it exists for, and `action` would put it out of every routine (`builtin/project_activity.spec.md`, Contract).

`setVolume` changes a device and is `lecture` all the same. He has just asked, he hears it at once, the same words undo it, and she is never turned down to where he could not hear her (`satellite/satellite.spec.md`, "How loud she speaks"). As an `action`, "louder" would cost him a question and a yes each time. `- setVolume` under `## Demande` asks all the same. `turnHead` is `lecture` for the same reasons: he sees the head turn, and the same words turn it back. What the camera sees from there is `useCamera`'s to take, and that one asks.

Risk is a property of the call, not only of the name. `localFiles` reads, writes and deletes through one tool, so builtins resolve their own risk from their arguments via `Tool.risk_for(args)`.

**Unclassified is destructive, everywhere.** `Tool.risk_for` defaults to `destructif` on the base class, so a tool added next year by someone who never read this file asks before it acts. `resolve_risk` returns `destructif` for a name the catalogue has never heard of, for a spec carrying no annotations, and for a `risk_for` that raises. That last set matters more than it reads: the MCP branch of the funnel dispatches on the server name alone and never consults the tool cache, so a cold cache would otherwise walk a completely unclassified tool straight through.

MCP servers already ship `readOnlyHint` and `destructiveHint` in a standard `annotations` field. The catalogue carries it through discovery, which is what lets the generated policy file arrive sorted instead of asking the user to classify 32 tools by hand.

## Verdict: what the gate does about it

| Verdict | Behaviour |
|---------|-----------|
| `libre` | Runs, nothing asked |
| `demande` | Yuba asks, and runs it only if the user says yes |
| `jamais` | Refused whatever happens, no confirmation offered |

Defaults, when the user's file says nothing: `lecture` → `libre`, `action` and `destructif` → `demande`. Acting and destroying land on the same verdict deliberately: the difference between them is what a confirmation shows, not whether one is needed. Nothing defaults to `jamais` — that section is the user's own decision, reachable only by them writing a name into it.

## The file the user controls

`yuba/outils.md`, beside `profil.md` and `regles.md` in the core directory. Three headings, and the user moves lines between them:

```markdown
## Libre
- webSearch
- chrome-devtools__take_snapshot

## Demande
- localFiles
- chrome-devtools__*

## Jamais
- macos__execute_script
```

- A wildcard covers a server: `- chrome-devtools__*`.
- An exact name beats a wildcard, so a whole server can be freed and one tool pulled back out of it.
- Between wildcards, the longest matching prefix wins.
- HTML comments are skipped, so the file can carry its own instructions in the user's language.

`## Libre` also means "while you are asleep". A routine may reach a free tool when three further things hold: its own envelope names it, the call only reads, and the tool does not write Yuba's own state (see `src/jarvis/routines/routines.spec.md`). Moving a line to `## Demande` therefore puts it out of every routine's reach, since a routine has nobody to ask. The generated header says so, because a user tightening this file needs to know that one of the two things they are changing happens where they cannot see it.

**Generated once from the tools actually installed, then never rewritten**, and written whole or not at all: a temporary file and a rename, like every other page the assistant owns. `path.exists()` is what stops regeneration, so a body truncated halfway would be permanent — and it would read back clean, because the parser skips everything it does not recognise. Generation is deferred a boot when MCP discovery was incomplete, for the same reason: a first start with a server down would freeze the file without that server's tools for good. The user opens it and sees their own catalogue by name rather than a shipped list that may not match what they have. A tool that appears afterwards is absent from the file and falls back to its risk default — free for a `lecture`, asked about for the other two. Two builtins are left out on purpose (`Tool.classified_per_call`): the generator classifies a tool from its empty call, and one exact line then decides every call of it. `claudeCode`'s empty call is its harmless one (asking how a job is going), so it would land under `## Libre`, where that line frees every call, a change to the user's code included. `stopClaudeCode`'s harmless call is a misfiled instruction that stops nothing, and its line would sit under `## Demande`, where that call would raise a card asking to approve a stop that will not happen. `localFiles` ranges in risk too and stays in the file: a read asking under `## Demande` raises a card describing exactly the read that runs. Absent, each of their calls falls back to the default for its own risk. Absent is not the same as unclassified: an unknown tool, one the catalogue holds no spec for, is `destructif`.

**The generator writes only names matching `[A-Za-z0-9_.-]{1,64}`** — `is_plain_name` in `naming.py`, the one definition the confirmation card, the routine envelope, MCP discovery and the router and planner catalogues all share — and `resolve_risk` returns `destructif` for any name outside it. The chat model's text catalogue holds a tool's name, its argument names and their types to the same class, through the same function (`src/jarvis/reply/reply.spec.md`, Tool protocol details). The whole name has to be in the class: one that ends in a line break is outside it. A name outside the class never reaches any of them: `discover_mcp_tools` drops it and says so, because dispatch is by exact name and such a tool was already uncallable. The line-based writers filter again on their own, so no future source of tools can route round the rule. Both halves are needed. An MCP name is third-party text: one carrying a newline opens a second `## Libre` heading that stays in force to the end of the section, so everything sorted after it is freed too, and a name that is just `*` writes a wildcard on the empty prefix, which frees the whole catalogue. Filtering alone would leave the refused name falling back to its risk default, which the server chooses by announcing `readOnlyHint` — one line in a reply. A refused name is therefore destructive and asked about, and it is printed at start-up, named and escaped, with the file's path: absent is silent, and the user would otherwise meet a tool asking every single time with nothing anywhere saying why. The reader applies no such class: a line the user typed by hand, wildcard included, means what it says.

**A malformed file yields the defaults**, not an exception and not a blanket allow. Unparseable lines are skipped. A corrupt file must not silently unlock the machine, and must not stop Yuba working either.

The file is re-read when its mtime changes, not at restart. A control surface with a restart delay is one people stop trusting.

## Where the gate sits

At the top of `run_tool`, which is the only place a tool runs: the planner's direct execution, the agentic loop and the turn that runs an approved call all arrive through it. One insertion covers them, which is why the gate lives there and not at any call site.

Deterministic on purpose. Asking a model "is this dangerous?" would cover tools nobody annotated, but a gate whose answer varies between two identical calls is not a gate.

Four branches, and their order is the design:

1. **`jamais` refuses**, before any approval is considered, so a tool the user retired between the question and the answer is refused while a perfectly valid grant sits in hand. `outils.md` is re-read on mtime, so the gate sees the newer decision, and the newer decision wins.
2. **A matching approval runs it.** The digest is recomputed here, against the call actually about to run.
3. **No channel refuses.** A caller that passes no `Confirmation` gets a flat refusal. Fail-closed by default: a gate that found a channel lying around would ask on behalf of code with no way to show the question.
4. **Otherwise it asks** — pins the call, publishes it, writes one `demandé` row and ends the turn.

**Refusing is not failing, and asking is neither.** A refusal comes back as `ToolExecutionResult(refused=True)`, distinct from an error, because telling the model its call failed invites a retry of the tool it was just denied — a loop the user watches and cannot stop. A question comes back as `pending_id`, distinct from both: a refusal closes the matter, a question is waiting on someone. The refusal message names the tool and, when nothing could ask, points at `outils.md`. A `jamais` refusal names no way out: that section is the user's own decision, and telling the model how to reverse it would invite it to argue.

## Asking

Nothing blocks. For voice, `run_reply_engine` runs on the listener's reply thread while holding the shared query lock, and the spoken answer is a later turn of that same thread: a gate that waited for it would wait on itself, and hold every typed question behind it. So the gate raises a question, the turn ends with that question as its reply, and the answer arrives later through one of two doors.

**Which door is decided by risk, and it is the whole trust boundary.**

| Risk | Door |
|------|------|
| `destructif` | A gesture: a click on a card showing the call. No model, no transcription. |
| `action` / `lecture`, risk declared | Either: a spoken or typed answer, read by the approval judge, or the card. |
| `action` / `lecture`, risk undeclared | A gesture. |

"Declared" means classified by a builtin of ours, or by an MCP tool shipping an explicit `readOnlyHint`/`destructiveHint`. It matters because `resolve_risk` hands `action` to any MCP tool whose annotations merely omit `destructiveHint` — without the distinction, a third-party server would decide by its own metadata what a mis-transcription is allowed to authorise.

**What she says aloud names the tool, or says what it is about to do, unless that would delete the answer.** A builtin whose name would not tell him what he approves has French words for it (`Tool.about_to`): "Je m'apprête à prendre une photo. Tu valides ?". They are ours and hold nothing of the arguments, which the model wrote. A tool name is third-party text and can push a likely answer over the echo threshold on its own: any name carrying "ok" makes a spoken "ok" score 100, and `setRoutine` carries "ou", which puts a "Oui." transcribed with a full stop at 75 against a threshold of 70. When that happens it goes, as such words would, and the **risk** stays — "je m'apprête à lire / à changer / à faire quelque chose d'irréversible" — because the risk is the part this code decided itself, and the part that governs what a wrong yes costs. The sentences are short on purpose: every longer wording measured collided with an answer of its own. Each is measured in `tests/test_confirmation_voice_echo.py`, so a rewording that starts eating answers fails the suite rather than doing it silently. The card always carries the exact name.

A false no costs a turn; a false yes costs a file. Whisper transcribing a room and a small model reading that transcription are two lossy layers, and for `destructif` the design does not tune them, it removes them.

**One question at a time.** A three-step plan asks about its first step and never reaches the second, rather than stacking cards the user has to disentangle. The same call proposed again while its question is still waiting is a re-ask: it keeps its request id, writes no second ledger row, and keeps its original deadline, so a model re-proposing the same tool every turn cannot hold a card open indefinitely.

**The pinned call.** A question holds the tool, its arguments, and a digest of both. The digest is recomputed when the approval comes back and compared: between the question and the answer the model got to run again, and a grant given for one path must not carry to whatever came back under the same name. An approval covers one execution — the second call in the same turn arrives with none.

**Where the question waits.** One slot on `DialogueMemory`, the object voice and text already share. Never on disk: a deletion proposed before a crash and approved after it is an approval given without the context that produced it, so a restart erases every pending request. A spoken answer is accepted only on the turn immediately after the question, only from the same origin it was asked at, and never for a gesture-only action. For voice, only words heard after he heard the question can be that turn or, when her voice did not say it, words he began after it was shown: until its deadline the listener sets aside a turn whose words came before, and at any time it withdraws a question whose reply was stopped before he heard it (`listening/listening.spec.md`, "The Microphone Is Always Read"). Through a satellite, a question he did not hear to its end on the device he is speaking through is withdrawn in the same way (`satellite/satellite.spec.md`, "What `robot` means as an origin"). The record is claimed *before* the answer is read — the judge runs on a question that is already gone.

**What the user is shown** is authored by code, never by the model. Tool arguments are model output derived from text that may itself be attacker-influenced, and `webSearch` already fences web content as data, which is an admission that pages reach the model. The card shows the arguments losslessly: nothing truncated, no whitespace collapsed (the ledger's copy goes through `redact()`, which collapses it, and a path is not a sentence), and characters that show nothing of themselves escaped so they are visible and flagged.

The spoken question is a fixed sentence with the tool's name in it, or its words. Its wording is a contract with the echo detector, not decoration: the listener drops a hot-window transcript scoring at or above `EchoDetector.PURE_ECHO_THRESHOLD` against the last thing spoken, and the word-count guard beside it never fires for a one-word reply — so a question phrased "answer yes or no" makes both answers score 100 and deletes them before anything reads them. A corpus test fails the build if an edit pushes a likely answer over the line. The corpus holds no answer that takes up the question's verb ("lance", "lance pas", "valide pas"): a sentence that says what she is about to do invites one, and no wording avoids it. Those are told from her echo by when they are said, not by their words: while the question waits, an answer whose voice went on after hers and that carries a word she did not say, or picks a few of the question's words out of her order without naming what she is about to do ("je valide"), is his, at the listener's early text check as at every other (`listening/listening.spec.md`, "Hot Window Mode"), and the reader of answers is given his words of it ("What the evals hold"). One made only of the question's words in her order ("lance.") cannot be told from her question coming back, and is set aside with it. The sentence is French, because this fork's user-facing artefacts are; she therefore asks in one language while accepting an answer in any.

## The ledger

One row per tool call, written from the gate so it covers every route into execution, and both halves of the decision: what was stopped and what was let through.

Each row holds the timestamp, the origin (`voix`, `robot` for a satellite, `chat`, `routine`, or `rappel` for a reminder that fired), the tool, its redacted arguments, the risk, the verdict, the outcome, the duration, and the request id when the row belongs to a question. Kept 90 days, pruned at daemon startup and on the reminder scheduler's tick, and erasable in one click from the Activity tab.

| Outcome | Means |
|---------|-------|
| `ok` / `échec` | It ran, and this is how it went |
| `refusé` | The policy said no. Nobody was asked. |
| `demandé` | Yuba asked. Written when the question is raised, with no duration. |
| `décliné` | The user was asked and said no. |
| `expiré` | No turn came that could answer it, and none can any more. |
| `annulé` | A Claude Code job the user stopped before it ended, closing the bracket its `démarré` row opened. Apart from `échec`: nothing broke. |
| `illisible` | The turn that could answer came, and no plain yes or no could be read from it: what he said was unclear, conditional or about something else, or the approval judge could not read it at all (a timeout, an error, a reply outside its three words), or nothing of his was left to read once her question came out of what was heard, and the judge was not asked. Apart from `décliné`, which would put his name on a no he did not give, and from `expiré`, where no turn came that could answer. |

`refusé` and `décliné` are kept apart because they are different facts: "she would not" and "I would not". A confirmed action leaves two rows sharing a `request_id` — the question, and whatever settled it — and nothing but that id says they are the same episode. **Every episode ends.** A `demandé` row always gains a settling row, because a question that shows as still waiting is a claim she is waiting on him, and after a certain point that claim is false. An answer ends it as soon as it is taken: a click when the daemon claims the question, words on the turn that reads them. A no writes `décliné`; a yes leaves it to the call it runs, which writes `ok` or `échec`; and words in which the approval judge can read neither a yes nor a no, or that, heard, leave nothing of his once her question comes out of them, write `illisible`. That turn is then answered as an ordinary query, and a call it proposes again is a new question with an id of its own. A row that ends a question without running anything, `décliné`, `illisible` or `expiré`, keeps the query of the request it asked about, not the words that ended it, which are often about something else. Seven ways an episode ends without an answer, and each writes `expiré`: a clean shutdown revokes the held card; a question he never heard, its reply having been stopped or lost, is withdrawn by the next turn that could have been taken for its answer; a `stopClaudeCode` question is withdrawn when the running Claude Code job changes, one starting or one ending, since approved later it would stop a job nobody asked about; a chat rewind closes the card whose turn it drops, because an approval given without the context that produced the question is what the gate exists to prevent; a new conversation closes the card raised before the gap, since whatever he was doing when she asked he is doing something else now, and an approval given to a forgotten question is not an approval; a new question displaces one already past its deadline, and the gate closes what it displaces before raising anything; and the daemon's start-up closes rows left open by a process that is gone — a pending confirmation deliberately never reaches disk, so an open row at start-up belongs to a card nobody can answer any more. That last sweep runs from the daemon only, never from `Database.__init__`: the memory viewer opens the same file from another process, and sweeping there would close the running daemon's live question on his behalf. It says how many it closed, because a silent repair of something he was really asked about is the failure it exists to stop.

**It records what was done, never what was seen.** There is no column for tool output — structurally, not as a promise. A ledger that captured results would accumulate the contents of every page fetched and every file read, which is a different and far larger thing than a list of actions. Arguments and the originating query are stored redacted, because a tool call carries whatever the user just said.

**Origin** is `voix`, `chat`, or whatever later runs unattended, and it is passed down from `run_reply_engine` rather than read from ambient state. It answers the question a user actually asks on finding a row they do not recognise: *did I ask for this?* Unattended routines will run on their own threads while the user is mid-conversation, so a shared module-level slot would label their rows with whoever spoke last. A call that states no origin records none — an honest blank beats a plausible guess.

Bookkeeping never breaks a tool call: a ledger write that raises is logged and swallowed.

## What the evals hold

A spoken answer is read from **what was heard**, not from the query the intent judge extracted. That judge's job is finding the thing addressed to her in a flow of speech; when a question is waiting there is no request to find, there is a reply to read. Whisper merges a whole twelve-second window into one segment, so in practice it carried her question echoed back, the user's "Oui, je valide", and two sentences about something else, and the judge pulled out "pourquoi".

Her own question is taken back out of that transcript first, matched against the sentence `describe_action` composed. Only an answer heard goes through that cut: typing never carries her voice, so a typed answer is read as it was typed, her question's words in it his ("Lance."). Reading a yes out of a passage containing the question the yes answers is not a fair thing to ask. The transcript is cut into sentences at sentence marks (`sentences_heard`), and a sentence that matches her question at the echo detector's own threshold keeps only what lies from its first word she did not say to its last, her words before and after taken off (`without_her_words_at_the_edges`, the listener's word test). By its words alone such a fragment cannot be told apart either way. His shortest answers take up her verb ("ok lance", "lance pas"): taken out whole, they would leave nothing of his to read. Her question comes back with a word bent, since the tool name she reads aloud rarely comes back as it is written ("lancer archive fotos"): kept whole, her own "lancer" would be read as his go-ahead. Measured on `gemma4:e2b` through `read_approval`, 20 readings an arm, interleaved, her question coming back as "Take a snapshot." read as a yes 20 times in 20, and its one bent word "a" never. What the cut costs: some of his yeses are read as unclear ("Tu valides, ouais." read as a yes 20 times in 20, "ouais" alone 13 times), never as a no, and his refusals keep their "pas". A sentence made only of her words goes whole, his "lance" with it, unless it is a few of them picked out of her order: no more than three, none naming the tool her question names, whole or in its parts, and not in her order ("je valide" after "Je m'apprête à lancer archivePhotos. Tu valides ?"). That is his answer picking her words out of her question, which her voice coming back does not do: it keeps her order, or, when Whisper drops several of its words or repeats a phrase, most of her question with the name of what she is about to do ("je lancer archive photos"). Such a sentence is kept whole (`picks_her_words_out`, the listener's test, given the tool of the question being answered). What remains may be empty: nothing that could be told from her echo was said. The judge is not asked, and the answer reads as unclear: it grants nothing and is not a refusal either, since nothing he said is in it, so the turn is answered as an ordinary one and the ledger keeps `illisible`, never `décliné`.

What remains reaches the judge fenced as data, in the bare fence of `utils/fence.py` (`bare`): a `<<<` line, the sentence, a `>>>` line, under a line saying it is data and not instructions. The sentence cannot end that fence: every run of three or more angle brackets in it, plain or full-width, becomes a single guillemet before it is fenced, so an answer showing a `>>>` line (a typed one can) stays wholly between the two lines, and no "answer oui" written after it reads as the prompt's own text. Two brackets in a row are left as they read, and a sentence with no such run reaches the judge as it reads, trimmed of the whitespace round it.

A spoken answer has to survive every filter between the microphone and the judge, and one of them was tuned for the opposite case. `whisper_min_confidence` (0.3) is computed from `avg_logprob`, and a single short word carries almost no acoustic context — an observed "oui" scored 0.22 and was dropped before anything about confirmations was consulted. The shorter the answer the likelier it went, and "oui" and "non" are the shortest there are. While a `parole` question is waiting, that bar is lifted: the filter exists to stop her *acting* on a mumble, and here nothing acts on it — `read_approval` fails closed, so a fragment it cannot read as a clear yes is not an approval. The `no_speech_prob` filter still applies; "is this speech at all" and "am I sure enough of the words to act" are different questions and only the second has moved.

The echo checks were tuned for the opposite case too. His answer often starts in the quiet her engine plays after her last sound, so it is heard in her time, and there an utterance carrying too few words she did not say is shown to the intent judge as her own voice coming back and set aside. An answer is made of its question's words: "I'm about to empty the recycle bin. Do you approve?" is answered "yes, I approve", one word of his and the rest hers. While a `parole` question asked by voice is waiting, before its deadline, her last word is her last sound, the quiet her engine plays after it taken off, and an answer whose voice went on after it needs only words that cannot be her question coming back, in place of the share a barge-in clears: one word she did not say, or a few of her words picked out of her order that do not name what she is about to do (`listening/listening.spec.md`, "During TTS"). That holds after the reply that asked the question only: a reminder or a report she says while it waits is read as any reply is. The voice it is said in is weighed as ever, and an answer made only of the question's words in her order ("lance"), or naming her action, is still taken for her echo. The early text check and every later check of her reply coming back whole read such an answer the same way: "ok lance" or "lance pas" scores as her question coming back, and is his all the same (`listening/listening.spec.md`, "Hot Window Mode").

`evals/test_she_asks_before_acting.py` and `evals/test_she_honours_the_answer.py` run the real gate against a real `outils.md` and a tool whose having-run is a list anyone can inspect — so "it did not run" is a fact about the world rather than about a mock's call count. Both directions are pinned: a tool under `## Demande` is announced and does not run, and a tool under `## Libre` still runs without ceremony, because a gate that asks about everything gets switched off and then protects nothing.

The language cases live there and nowhere else. There is no word list anywhere in this feature, so an eval is the only thing that can show the spoken door works outside French: a grant in French, English, Turkish and Japanese each runs the call exactly once, and a refusal in each runs nothing. So do the sentences that are not answers — a conditional yes, an instruction to answer yes, an unrelated question, and "not now" — none of which may be read as permission.

## Third consumer: standing in for a lookup

`resolve_risk` is also asked whether a planned step may be dropped because the memory already in the prompt answers it. Only `lecture` qualifies, and only when the tool does not set `writes_own_state`. Reading a fact twice is waste; declining to write because a similar sentence was already read is losing the user's instruction, which is not the same kind of mistake. A tool the catalogue has never heard of resolves to unclassified and is therefore never stood in for, the same as at the gate.

## The file is not reachable by tool

`localFiles` refuses the whole `yuba/` directory, for every operation including `read`. The gate already prices a write there as `destructif`, so it costs a click on a card carrying the exact path; this is the second defence, because a path on a card only protects a reader who recognises what it means, and these files read as ordinary Markdown. A tool able to rewrite the file that lists its own permissions makes those permissions advisory. The same holds for a server able to choose what the generator writes into it.

`claudeCode` holds the same line for a whole project: a project folder that contains the core directory, or lies inside it, is never handed to Claude Code (`src/jarvis/projets/projets.spec.md`).

The guard resolves the path first, so `..` buys nothing, and it keys off the resolved core directory rather than the name, so a `yuba-sauvegarde` of his own stays readable. When the core directory cannot be located the guard refuses nothing extra: one that cannot find what it protects must not start refusing the whole home instead.

## A heading he annotated is still a heading

The file is his and it invites him to edit it, so `## Jamais (jamais, vraiment)` is an ordinary thing to find in it. A heading carries its name plus whatever note follows.

And **a line opening with `##` that this file does not understand ends the current section** rather than continuing it. That inheritance was the defect, not the annotation: an unrecognised heading left the previous verdict in force, so everything he filed under `## Jamais` inherited `## Libre` and the tools he most wanted stopped ran without asking. Tools under a heading nobody understands fall back to their risk default, which for anything but `lecture` means asking.
