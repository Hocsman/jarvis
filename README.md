# Jarvis

**A 100% private AI voice assistant that lives on your computer** (works offline). Talk naturally as if Jarvis is a third person in the room — say its name anywhere in your sentence and get conversational, context-aware responses. It remembers everything, always knows the current location and time, can search the web, read your screen, control Chrome, and much more with support for unlimited MCPs and tools without context rot. Sensitive info is automatically redacted before anything is saved to disk.

🔒 100% local processing. No subscriptions. No data harvesting. Automatic redaction of sensitive info. Free offline dictation included.

---

**Support Jarvis** [![GitHub Sponsors](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ff69b4?logo=github)](https://github.com/sponsors/isair) [![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5722?logo=kofi&logoColor=white)](https://ko-fi.com/isair)

---

<p align="center">
  <img src="docs/img/face.png" alt="Jarvis Face" width="400">
</p>

<p align="center">
  <img src="docs/img/memory-viewer-diary.png" alt="Memory Viewer - Diary" width="280">
  <img src="docs/img/memory-viewer-knowledge.png" alt="Memory Viewer - Knowledge Graph" width="280">
</p>

## Why Jarvis?

**🔒 Your data stays yours** - 100% local AI processing. No cloud, no subscriptions, no data harvesting. Automatic redaction of sensitive info. This is non-negotiable.

**🗣️ A third person in the room** - Unlike voice assistants that only respond to rigid commands, Jarvis understands conversations. It maintains a short temporary rolling context of what's being discussed, so when you ask "Jarvis, what do you think?" it knows exactly what you're talking about. Have it chime into discussions with friends, help debug code while you talk through problems, or weigh in on decisions.

**🧠 Never forgets** - Unlimited memory across conversations. Adapts tone naturally to the topic. Learns your preferences over time.

**🎙️ Free dictation** - Hold a hotkey, speak, release — your words appear in any app as text. Like WisprFlow, but free, offline, and private. No subscription, no cloud transcription.

**🔌 Extensible** - MCP integration connects Jarvis to thousands of tools: smart home, GitHub, Slack, databases, and more. Smart tool selection means adding more tools won't slow things down.

**📊 Transparent progress** - We track what works (and what doesn't) with automated evals. [See the suite →](evals/)

**🚧 Known limitations:** Jarvis is under active development. Primary development happens on macOS. Windows/Linux support may lag behind. On Windows, Qt is held at 6.9: 6.10 and later fail to load `Qt6Core.dll`, so upgrading PyQt6 by hand breaks the app. We're building in the open, [issues](https://github.com/Hocsman/jarvis/issues) and [contributions](https://github.com/Hocsman/jarvis/pulls) welcome!
- No mobile apps ([upstream #17](https://github.com/isair/jarvis/issues/17))
- "Stop" commands during speech sometimes get filtered as echo ([upstream #24](https://github.com/isair/jarvis/issues/24))
- Dictation is not available on macOS 26+ (Tahoe) due to a pynput incompatibility ([upstream #172](https://github.com/isair/jarvis/issues/172))
- The packaged macOS app starts with the floating orb instead of the dashboard, because Qt WebEngine cannot be shown from that bundle (the memory viewer opens in your browser)
- With the default `gemma4:e2b` chat model, the knowledge graph does not split a topic that has grown too large: the splits that model proposes lose a third of the facts or more, so they are refused and the topic stays whole. Its new facts are then added as they come, without being merged with what it already holds. A remote model such as `gemini-2.5-flash` splits it
- With the default `gemma4:e2b` chat model, a request repeated after Jarvis could not reply is carried out again more often than not (the message is sent twice), although the conversation holds what the first attempt did. A remote model such as Claude Haiku 5.5 does not send it twice
- With the default `gemma4:e2b` chat model, a small robot's camera is of little use: that model misreads the photos, and `gpt-oss:20b` takes none. A remote model such as Claude Haiku 5.5 reads them

<details>
<summary><strong>See it in action</strong> (example conversations)</summary>

**Chiming into conversations** (the magic moment):
```
👤 Alice: I wonder what the weather will be like tomorrow
👤 Bob: Yeah, we should check before planning the picnic
👤 Alice: Jarvis, what do you think?
  📝 Heard: "What do you think Jarvis?"
  🧠 Intent (wake word): directed → "what do you think about the weather for the picnic"

✨ Working on it: what do you think about the weather for the picnic
  🧰 Tool: getWeather…
  💬 Generating response...

🤖 Jarvis
Tomorrow looks great for a picnic! Sunny with highs around 22 degrees...
```
Jarvis understood the entire conversation and gave a contextual answer — no need to repeat the question.

**Browser automation via MCP:**
```
  📝 Heard: "Open YouTube Jarvis."
  🧠 Intent (wake word): directed → "open YouTube"

✨ Working on it: open YouTube
  💬 Generating response...

🤖 Jarvis
I have opened YouTube for you.
```

**Personalised news search:**
```
  📝 Heard: "What are some news from today that might interest me Jarvis?"
  🧠 Intent (wake word): directed → "what are some news from today that might interest me"

✨ Working on it: what are some news from today that might interest me
  🧰 Tool: searchMemory…
  🧰 Tool: webSearch…
  💬 Generating response...

🤖 Jarvis
Here's a quick snapshot of today's headlines...
```

**Natural wake word placement** (say "Jarvis" anywhere):
```
  📝 Heard: "Give me a random topic to discuss Jarvis."
  🧠 Intent (wake word): directed → "give me a random topic to discuss"

✨ Working on it: give me a random topic to discuss
  💬 Generating response...

🤖 Jarvis
How about the Fermi Paradox? Given the vast number of stars...
```

**Echo detection** (Jarvis ignores its own speech):
```
🤖 Jarvis
I have opened YouTube for you.

👂 Listening for follow-up (3s)...
  📝 Heard: "I have opened YouTube for you."
  🔇 Heard (echo): "i have opened youtube for you."
💤 Returning to wake word mode
```

</details>

## Quick Install

### 1. Install Prerequisites

| Platform | Requirement |
|----------|-------------|
| **All** | [Ollama](https://ollama.com/download) |

### 2. Download Jarvis

Get the latest from [GitHub Releases](https://github.com/Hocsman/jarvis/releases):

| Platform | Download | Run |
|----------|----------|-----|
| **Windows** | `Jarvis-Windows-x64.zip` | Extract → Run `Jarvis.exe` |
| **macOS** | `Jarvis-macOS-arm64.zip` | Extract → Move to Applications → Right-click → Open |
| **Linux** | `Jarvis-Linux-x64.tar.gz` | `tar -xzf` → Run `./Jarvis/Jarvis` |

Jarvis starts listening automatically — just say "Jarvis" and talk!

<p align="center">
  <img src="docs/img/setup-wizard-initial-check.png" alt="Setup - Initial Check" width="200">
  <img src="docs/img/setup-wizard-model.png" alt="Setup - Model Selection" width="200">
  <img src="docs/img/setup-wizard-whisper.png" alt="Setup - Whisper" width="200">
  <img src="docs/img/setup-wizard-dictation.png" alt="Setup - Dictation" width="200">
  <img src="docs/img/setup-wizard-mcp.png" alt="Setup - MCP Servers" width="200">
  <img src="docs/img/setup-wizard-complete.png" alt="Setup - Complete" width="200">
</p>

<p align="center">
  <img src="docs/img/logs.png" alt="Real-time Logs" width="500">
</p>

## Features

- **Conversational Awareness** - Understands ongoing discussions. Ask "Jarvis, what do you think?" and it knows what you're talking about. Works naturally in multi-person conversations, and keeps the thread of a long one: the latest exchanges word for word, what came before through the diary it writes as you talk (how much it reads word for word: `dialogue_context_max_chars`, under **⚙️ Settings → 🧠 Memory & Dialogue**).
- **Text Chat** - Type to Jarvis alongside voice. Voice and text share one conversation, so a follow-up typed in the chat window continues a voice discussion. Text never speaks. Open it from the tray menu (`💬 Chat`) while Jarvis is listening. The window is a frameless phone-style panel (drag it by its top bar, resize it from the corner grip) and shows a local status banner while Jarvis starts, stops, or needs to be restarted. Each sent message has a rewind (⟲) button that rolls the shared conversation back to that message and asks Jarvis again; that rewinds the voice context too, since they are one.
- **Unlimited Memory** - Never forgets. Searches across all your conversation history. Memory Viewer GUI included.
- **Adaptive Tone** - Automatically surgical for code, pragmatic for business, encouraging for wellbeing — no manual mode switching
- **Smart Tool Selection** - Embedding-based relevance filtering picks only the tools needed per query — add unlimited MCP tools without performance degradation
- **Built-in Tools** - Reading the text on your screen and reading your agenda (see the next two entries), web search (DuckDuckGo → Brave → Wikipedia fallback chain with auto-fetch), weather, time & timezones, file access, location awareness, remembering things you ask it to, handing a project to Claude Code (and stopping it), reading what changed in your projects from their git history, looking through a small robot's camera, turning its head and setting how loud it speaks, plus a tool-discovery escape hatch the agent uses to widen its own toolset mid-reply
- **Reads What Is on Your Screen** - "What does this error say?", "read me what is on my screen". On Windows it captures your monitors and reads the text with the recogniser built into Windows; on macOS you drag a rectangle and Tesseract reads it (`brew install tesseract`). The picture is read on your machine and never sent anywhere. **The text it finds is handed to the chat model like any other tool result, so with a cloud chat model the text of whatever is on your screen goes to that provider.** It reads text only, not pictures. **It asks before each reading**, and a spoken "yes" or a click is enough; nothing is captured before you answer. `yuba/outils.md` decides: `- screenshot` under `## Demande` asks, under `## Libre` it reads without asking, under `## Jamais` it is off. If your `outils.md` was generated by an earlier version, the line sits under `## Libre`: move it under `## Demande` to be asked. A routine can never read your screen, whatever that file says. Windows reads the languages of your Windows profile; if none has text recognition, add one under Settings › Time & language › Language & region. Not available on Linux
- **Reads Your Agenda** - "What do I have tomorrow?", "am I free on Thursday afternoon?". Off until you name a source under **⚙️ Settings → ✨ Features → Agenda Source**: an `.ics` file, or the private `https://` iCal address of your calendar (Google Calendar, Outlook and iCloud each give one). No account, no sign-in, and it can only read: nothing in it can create, move or answer an event. **What it reads is handed to the chat model like any other tool result, so with a cloud chat model it goes to that provider**: only the time, title and place of the events on the days you asked about. Descriptions, attendees and meeting links are never read out of the calendar. **It asks before each reading**, and a spoken "yes" or a click is enough; `- readAgenda` under `## Libre` in `yuba/outils.md` lets it read without asking. A routine can never read your agenda, whatever that file says. Details under [Configuration](#configuration), "Agenda"
- **Memory You Can Read** - Say "remember that…" or correct a mistake, and it goes into two plain Markdown files you can open, edit, and back up. Nothing is written by inference: only what you actually said, dated and attributed, and a correction strikes the old line through instead of erasing it
- **Reminders That Survive a Restart** - "Remind me in twenty minutes to take the dish out", "on Thursday, remind me to call the accountant". Says the time back so you can catch a misheard day in the same turn, in any language. A laptop shut through the due time still gets told — late, and saying how late. See and cancel them in the Memory Viewer, and switch the whole thing off under **⚙️ Settings → ⏰ Rappels**. On an all-local install the time is read on your own machine or network, by `reminder_model` if you set one: an Ollama tag runs on Ollama, and with LM Studio or `llama-server` as your provider, one of its model IDs runs there. With a cloud chat model, that model reads it: the sentence has already gone there in the same turn, and a small local model misreads about one time in two
- **It Proposes, You Decide** - Ask what it has noticed about you and it reads your own diary for things you never said outright, then writes each one as a question in `yuba/appris.md`. Nothing there is a belief: no reply ever reads that file, and a proposal sitting in it for six months changes nothing. Tick a box and it moves into your profile marked `confirmé`; cross a line out and it is never offered again. You can rewrite the sentence before agreeing to it, which is the point: what gets saved is your wording, not its guess. Only ever runs when you ask, never on a schedule and never while you sleep. There is an Appris tab in the Memory Viewer too, where a click lands straight away instead of waiting for your next question
- **Goals It Keeps Track Of** - "I'm preparing for an interview at Datadog, done when I have their answer." It goes into `yuba/objectifs.md`, another plain file you own, and one line per open goal sits in its context so it recognises the subject when it comes up weeks later. Progress is whatever you tell it, dated and attributed to you; it never writes down what it inferred on its own. It can say a goal *might* be finished and ask, and it cannot say it *is*. Closing one is your word, never its conclusion. A goal is something it remembers and brings up, not something it runs: it has no schedule and no tools of its own. A routine can work for one (next entry), and even then nothing is written to the goal but what you say. See them in the Objectifs tab
- **Routines That Run While You Sleep** - "Every morning at 7, summarise my mail." Creating one asks your permission first, because it is a standing grant rather than a single action, and she reads the tool names back so you can narrow them on the spot. Each routine gets its own envelope of tools, written in a Markdown file you own: it can only ever read, only inside that envelope, and only tools you already let it run freely. Delete the block and the routine is suspended; an empty tool list means nothing, never everything. Every morning writes a dated page in `yuba/journal/`, including what it was stopped from reaching and why, and a routine that produces nothing several runs running stops itself and says so. A routine can work for one of your goals ("every morning at 8, look for new listings for my cargo bike goal"): the card names the goal and she says it back once the routine is set; each run is handed that goal's text, and nothing else about you unless its block also says `mémoire: oui`; what it searches for then carries the goal's subject to whatever its tools reach; and what it finds goes to the journal for you to read, never into the goal. Close the goal and the routine is suspended, which the Routines tab shows. Stop one by asking, or from the Routines tab
- **Hands Your Projects to Claude Code** - "Ask Claude Code to add a logout button to tartipay", "ask it how authentication works in pianoscore". Any sub-folder of the folder you name becomes a project, found from the name you say. Claude Code works on it in the background and Jarvis tells you what it did when it is done, aloud or in the chat window; a follow-up within half an hour continues the same session, and "stop Claude Code" stops a task early. A change needs a click on a card showing the exact task, a question does not. **This is the one feature that sends your code to a cloud**: Claude Code runs on Anthropic's models under your own Claude Code account, so it is off until you name a folder under **⚙️ Settings → 🛠️ Projets**. Needs the `claude` command installed
- **Asks Before It Acts** - Every tool declares what it does to the world, and a plain-text file you own decides which ones run freely and which need your say-so. It is generated once from the tools you actually have installed, then belongs to you. A tool nobody classified is treated as destructive, so it asks
- **Destructive Actions Need a Click** - Reads and recoverable changes can be approved by answering out loud, in any language. Anything that may not come back is approved on a card showing the exact call, or not at all — a mis-heard word must never be able to delete a file
- **A Record of What It Did** - One line per tool call: what ran, what it cost, what you allowed and what you refused. Deliberately no record of what it *saw* — no page contents, no file contents, no tool output
- **Knowledge Graph Memory** - Self-organising memory of what it has looked up for you, which auto-splits by topic and surfaces relevant knowledge automatically
- **Natural Voice** - Say "Jarvis" anywhere in your sentence, interrupt with "stop" (while it thinks as well as while it speaks), follow up without repeating the wake word. It keeps listening while it thinks: a question asked meanwhile is answered next, and a question asked twice before its answer comes is answered once. With echo cancellation on, a question you surely ask it while it speaks (its name in it, spelled as you configured it, or one it is sure was for it) cuts its reply short and is answered next; questions you asked before it and it has not started answering are dropped. Otherwise a question it takes while speaking gets a short chime, when **⚙️ Settings → ✨ Features → Thinking Tune and Chime** is on
- **Hears You Over Its Own Speakers** - What Jarvis plays is taken out of the microphone before Jarvis listens to it (WebRTC's echo canceller, run on your machine; no sound leaves it), so its own voice rarely reaches the speech recogniser and you can use speakers rather than headphones. While you talk over it your words come through, a little quieter. It needs a mono microphone at 8, 16, 32 or 48 kHz: another format is heard as captured, and the console says so. Dictation is not cleaned. Switch it off under **⚙️ Settings → 🎤 Voice Input → Echo Cancellation**. It does not see the Chatterbox voice. While its voice is taken out and **Hot Window** is on (the follow-up window after its replies), you can follow up over it without its name: what it is sure was said to it cuts its reply and is answered. Its name still works, and a guest or the television heard over it can cut it and be answered when the judge takes it for you; with a hosted intent-judge model, what is said near it then is read by that model. Switch off Hot Window or Echo Cancellation to need its name every time
- **Lives in a Small Robot** - Optional: a StackChan, or any ESP32 board running the open-source xiaozhi firmware, can be its ears and mouth in another room, in the same conversation as the microphone and the chat window. Show it something and ask "what is this?", or tell it where to look, when it has a camera and a head that turns. Off by default (see Satellites under [Configuration](#configuration))
- **Fast Stop** - Use the tray action `⚡ Stop Now (Skip Diary)` to release local model resources quickly when you need your machine back immediately.
- **Dictation Mode** - Free, offline alternative to WisprFlow — hold a hotkey, speak, release to paste text into any app
- **MCP Integration** - Connect to thousands of external tools (Home Assistant, GitHub, Slack, etc.)
- **A Face That Speaks** - Optional: a portrait you choose, animated on your own GPU so its lips follow her words closely enough to lip-read, shown in the tray's face window. Off by default; needs a source install, the Kyutai voice and an NVIDIA GPU (see Text-to-Speech under Configuration)

## System Requirements

| Hardware | VRAM | Model |
|----------|------|-------|
| Most users | 8GB+ | `gemma4:e2b` (default) |
| Better quality | 16GB+ | `gemma4:e4b` |
| High-end | 24GB+ | `gpt-oss:20b` |

> **Note:** VRAM requirements include the intent judge model (`gemma4:e2b`) which is always loaded alongside the chat model for voice intent classification. The default model shares this, so no extra VRAM is needed.

The setup wizard will guide you through model selection and installation on first launch.

## Configuration

Most users won't need to change anything. Open **⚙️ Settings** from the tray menu, or the ⚙️ gear at the top right of the dashboard, to configure Jarvis through a graphical interface — no JSON editing required. Settings are saved to `~/.config/jarvis/config.json`.

<p align="center">
  <img src="docs/img/settings-window.png" alt="Settings Window" width="500">
  <img src="docs/img/settings-mcp.png" alt="Settings - MCP Servers" width="500">
</p>

<details>
<summary><strong>Permissions — what it may do on its own</strong></summary>

Jarvis reads and writes files, drives your browser through MCP servers, and can run scripts. Which of those it does without asking is your decision, taken in a file you can read:

`~/.local/share/jarvis/yuba/outils.md`

It is generated at first start from the tools you actually have installed — your own catalogue, by name — and then never rewritten. Three sections, and you move lines between them:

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

- `## Libre` runs without asking. `## Demande` asks first. `## Jamais` is refused whatever happens, with no way to override.
- `- server__*` covers a whole MCP server; an exact name beats a wildcard, so you can free a server and pull one tool back out of it.
- A tool that appears after the file was written is absent from it, so it falls back to the risk it declares, and a tool declaring none counts as destructive: a read runs freely, anything else asks.

**How it asks.** Reads and recoverable changes can be answered out loud, in whatever language you speak; a small model reads the answer, and anything it cannot read plainly is treated as "not an answer" rather than as a yes. Anything destructive is different: it shows a card with the exact call — full path, nothing truncated — and needs a click. No setting relaxes that. A false no costs you a turn; a false yes costs you a file, and speech recognition plus a language model are two lossy layers to put in front of that.

**What it records.** Every tool call leaves one line in the **📋 Activity** tab of the Memory Viewer: what ran, its risk, what you allowed, what you refused, and how long it took. There is deliberately no record of what it *saw*.

Timings and the model that reads a spoken answer live under **⚙️ Settings → 🙋 Permissions**. Set `confirmation_model` to a local model if you want that reading kept off the network.

</details>

<details>
<summary><strong>Agenda: letting it read your calendar</strong></summary>

Name where your calendar is read from, in **⚙️ Settings → ✨ Features → Agenda Source** or in `config.json`:

```json
{ "agenda_source": "C:/Users/you/Documents/agenda.ics" }
```

or the private iCal address your calendar service gives you:

```json
{ "agenda_source": "https://calendar.example.com/ical/your-private-token/basic.ics" }
```

- **Read-only.** There is no account and no sign-in, so nothing Jarvis holds could change your calendar. Empty (the default), the tool is off and is not shown to any model.
- **What leaves your machine to read it.** A file: nothing. An address: one HTTPS request to the host that already holds your calendar, each time you ask and say yes. Plain `http://` is refused. Nothing is cached or written to disk.
- **The address is a secret**: whoever holds it can read your calendar. It stays in `config.json` and is kept out of every reply, error and log line.
- **What goes to the chat model.** The time, title and place of the events on the days you asked about, and nothing else: descriptions, attendees and meeting links are never read out of the calendar. With a cloud chat model that text goes to its provider; with a local one it stays home.
- **It asks first.** A spoken "yes" or a click on the card is enough, and nothing is read before you answer. Move `- readAgenda` under `## Libre` in `outils.md` to be asked no more, or under `## Jamais` to switch it off.
- **Never in a routine**, whatever `outils.md` says.
- An event it cannot place (an unknown time zone, a date it cannot parse) is counted and said, never silently dropped, and a source that cannot be read is an error with its reason, never an empty day.

</details>

<details>
<summary><strong>Projects: handing work to Claude Code</strong></summary>

Install [Claude Code](https://docs.anthropic.com/en/docs/claude-code) and sign in once in a terminal, then name the folder that holds your projects:

```json
{ "claude_code_projects_dir": "C:/Users/you/Projets" }
```

- Every sub-folder is a project, matched from what you say ("piano score" finds `pianoscore`). Two close matches, and it asks which one.
- Ask whether it can work on your projects and it says yes, then asks which one and what to do. A small chat model such as the default `gemma4:e2b` is not told it can, because it does not look up a tool the router left out: with one, a request reaches Claude Code only when the router offers the tool, and it may answer that it has no access to your code.
- A task that changes code shows a card with the project and the exact task, and runs only on a click; Claude Code may edit files but not run commands. A question runs without asking, and Claude Code may then only read: editing, commands and web access are denied, whatever the project's own Claude Code settings allow. Write `- claudeCode` under `## Demande` in `outils.md` if you want to be asked every time.
- One task at a time, stopped after `claude_code_timeout_sec` (30 minutes by default). Ask "how is Claude Code doing?" at any point.
- Say "stop Claude Code" to stop a task early, without stopping Jarvis: it asks first, then tells you once the task has actually stopped. What Claude Code already changed stays changed. Put `- stopClaudeCode` under `## Libre` in `outils.md` to skip the question (if your file already lists it under `## Demande`, move that line rather than adding one).
- `claude_code_command` takes the full path of the executable if `claude` is not on the `PATH` Jarvis sees.

The task and whatever files Claude Code reads go to Anthropic, under your Claude Code account. Routines can never use it.

**What changed in your projects.** The same folder lets her answer "what did I do today?" or "where is quillon at this week?" from git, on your machine, in one reading of every project: the time and title of each commit of the period on your local branches, and the names of the files not yet committed. A project where nothing changed is named with the date of its last commit. It only reads: no commit message body, author or file content is read out, git runs with the repository's own `fsmonitor` turned off and without touching the index, and a folder that is not a git repository is named and skipped. What it returns goes to the chat model like any tool result, so with a cloud model the commit titles and file names go to that provider. It runs without asking, and a routine can use it: add `- projectActivity` to a routine's `outils:` for an evening debrief. Write `- projectActivity` under `## Demande` in `outils.md` to be asked first (routines then cannot use it), or under `## Jamais` to switch it off. It needs `git` on the `PATH`.

</details>

<details>
<summary><strong>LLM Provider (Ollama, OpenAI-compatible or Anthropic)</strong></summary>

By default Jarvis runs everything locally through [Ollama](https://ollama.com): no API keys, nothing leaves your machine. If you already run an OpenAI-compatible server (**LM Studio**, **oMLX**, **llama.cpp**'s `llama-server`, **vLLM**, **LocalAI**, …) you can point Jarvis at it instead. Your data still only travels to the servers you control.

The tray always shows where the conversation goes: a line under the status in its menu, and the icon's tooltip, read **☁️ Conversation → Anthropic** (or the server's name) when a model is off your network, and **🏠 Conversation stays on this computer** (or **on your network**) when it is not. It is read from the settings; while Jarvis is listening it also names what Jarvis read when it started, so settings saved without a restart never hide where it still sends. It covers the conversation only: tools you ask for that reach the web (web search, weather, MCP servers, Claude Code) are not in it.

Pick the provider in the Setup Wizard's first step, or under **⚙️ Settings → 🔌 LLM Provider**. No JSON editing required. For reference, the underlying keys are:

```json
{
  "llm_provider": "openai_compatible",
  "llm_base_url": "http://localhost:1234/v1",
  "llm_api_key": "",
  "llm_chat_model": "your-served-model-name"
}
```

- `llm_base_url`: your server's OpenAI API base URL (LM Studio defaults to `http://localhost:1234/v1`).
- `llm_api_key`: only if your server requires one; leave empty otherwise.
- `llm_chat_model`: whatever model name your server exposes.

**Embeddings** (used for memory search) can run on a different backend. If your chat server has no embeddings endpoint, leave the embedding model empty to fall back to Ollama, or route embeddings explicitly:

```json
{
  "embedding_provider": "ollama",
  "embedding_model": "nomic-embed-text"
}
```

Leave `embedding_provider` empty to use the same provider as chat. When no embedding model is available, memory search degrades gracefully to keyword search.

**Anthropic (Claude API, remote).** `llm_provider: "anthropic"` talks to Anthropic's own API directly with your key, one intermediary fewer than a router like OpenRouter. Unlike everything above, **your conversations then leave your machine** for Anthropic's servers. Set it under **⚙️ Settings → 🔌 LLM Provider** (the Setup Wizard does not offer it):

```json
{
  "llm_provider": "anthropic",
  "llm_api_key_env": "YUBA_ANTHROPIC_KEY",
  "llm_chat_model": "claude-haiku-5-5",
  "intent_judge_model": "claude-haiku-5-5"
}
```

- `llm_api_key_env`: the name of an environment variable holding your key, so the key never sits in `config.json`. Use a name of your own: if you also hand projects to Claude Code, an `ANTHROPIC_API_KEY` variable would make Claude Code bill the API instead of your subscription.
- Model names are Claude model IDs (`claude-haiku-5-5`, `claude-sonnet-5-5`, …). Any other name (`qwen2.5:3b`) runs on your local Ollama, so you can keep the small roles local; startup tells you which `ollama pull` they need.
- Switching provider leaves the key fields shared: an Anthropic key is never sent to another provider, and another provider's key is never sent to Anthropic. Jarvis says so and sends nothing until the right key is set.
- Embeddings stay on Ollama: Anthropic has none.
- Reasoning is off for every role unless you turn on its thinking setting (Chat Thinking Mode, Intent Judge Thinking Mode).

</details>

<details>
<summary><strong>Power and Startup</strong></summary>

Jarvis favours fast first responses by default: it warms Whisper, the chat
model, the intent judge and the tool router (on the tool list it reads for
every request, when the router has a model of its own) and waits for the
voice to finish warming up before announcing that it is listening, so the
first reply speaks at once, and asks Ollama to keep those models loaded for 30 minutes,
or longer if `OLLAMA_KEEP_ALIVE` tells Ollama to. On Macs or
laptops where heat and battery matter more than instant first-token latency,
enable **⚙️ Settings → ✨ Features → Low Power Mode**.

```json
{
  "low_power_mode": true
}
```

Low Power Mode skips LLM startup warmup and shortens Ollama model residency for
the intent judge to 1 minute. Whisper still warms so voice input
is ready, and the voice is still waited for so the first reply is heard at once. The first LLM-backed request after startup or idle may be slower.

**Latency journal.** To find out where the time goes in a spoken exchange,
Jarvis keeps one line per voice turn with the duration of each stage (speech
recognition, intent judge, waiting for you to carry on, tool router, planner,
reply) and the delay until the first sound. It holds durations and counts only,
never what you said or what was answered, and it stays on your machine. From a
source checkout with the project's environment active (the installer build has
no viewer for it yet), read it with the first command and erase it with the
second:

```bash
python scripts/latency_report.py --days 7
python scripts/latency_report.py --clear
```

The settings are under **⚙️ Settings → 🔧 Advanced**:

```json
{
  "latency_journal_enabled": true,   // set to false to stop recording; it is erased at the next start
  "latency_journal_days": 30         // older lines are dropped at start-up
}
```

</details>

<details>
<summary><strong>Speech Recognition (Whisper)</strong></summary>

#### Language Modes
- **Multilingual** (default, 99 languages): `"whisper_model": "medium"`
- **English Only** (slightly better English accuracy): `"whisper_model": "medium.en"`
- **One language you name**: `"whisper_language": "fr"` (Settings, *Speech Recognition*, Language). Whisper then transcribes only that language, for voice and dictation: no more phrases invented out of silence in other languages, and a short word like "stop" is not spelled in another script. Leave it empty if you speak several languages to it. A code Whisper does not know, or another language than English with an English-only (`.en`) model, is ignored with a warning in the log.

#### Model Sizes
| Model | English | Multilingual | Download | VRAM | Speed |
|-------|---------|--------------|----------|------|-------|
| Tiny | `tiny.en` | `tiny` | ~75 MB | ~1 GB | ~10x |
| Base | `base.en` | `base` | ~140 MB | ~1 GB | ~7x |
| Small | `small.en` | `small` | ~465 MB | ~2 GB | ~4x |
| **Medium** | `medium.en` | `medium` | ~1.5 GB | ~5 GB | ~2x |
| Large V3 Turbo | - | `large-v3-turbo` | ~1.5 GB | ~6 GB | ~8x |
| Large V3 | - | `large-v3` | ~3 GB | ~10 GB | 1x |

Speed is relative to the original large model. [Source](https://github.com/openai/whisper)

#### GPU Acceleration (Windows)
If you have an NVIDIA GPU, Jarvis can use CUDA for much faster speech recognition. The Windows installer offers an optional CUDA download during setup. For development:
```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```
CUDA is detected automatically — no configuration needed.

#### Hallucination Filters
Whisper sometimes produces confident but false transcriptions during silence or background noise (e.g. news-show intros, music). Most never come out: with `"whisper_vad": true` (the default, *Use VAD Filter* under *Speech Recognition* in Settings), Whisper's voice detector cuts what holds no speech before it transcribes, for voice and dictation alike (not on the MLX backend, which has none). If the detector cannot load, the log says so at start-up and Whisper transcribes without it. Two thresholds filter what remains before it reaches the intent judge:

- `"whisper_min_confidence": 0.3` — drops segments whose `avg_logprob`-derived confidence falls below this value. Raise if you see low-confidence noise leaking through; lower if real speech is being dropped.
- `"whisper_no_speech_threshold": 0.5` — drops any segment whose `no_speech_prob` is at or above this value, regardless of `avg_logprob`. Catches the case where Whisper is confident about a hallucinated phrase but its own no-speech signal says the audio was silent. Applies to both the faster-whisper and MLX backends.

Both thresholds are exposed in the Settings window under *Speech Recognition*.

What gets past them, typically a subtitle credit or the closing line of a video ("Thank you.", "See you in the next video") in a language nobody in the room speaks, is left to the intent judge: when it says a phrase is not speech, the assistant does not answer it, even just after a reply when it is otherwise waiting for your follow-up, and does not add it to a question you are still asking. How much it catches depends on the judge model: the default small `gemma4:e2b` recognises most subtitle credits but usually not the closing lines of videos, which a larger judge model catches.

#### Names It Should Know
Whisper tends to turn a rare name into a word it knows (a town called "Varnelle" can come back "Varnel"). Your `weather_city` is passed to Whisper as a hint on every transcription, and you can add other names (places, people, products) to `"whisper_vocabulary"` (*Names to Know* under *Speech Recognition* in Settings):

```json
{
  "weather_city": "Varnelle",
  "whisper_vocabulary": ["Ostrevane", "Pont Sarrel"]
}
```

The names never leave your machine: they go to the Whisper model that runs on it, and nowhere else.

Keep the list short: each name also attracts words that sound like it, so a place whose name is close to your town's can come out as your town. The hint holds about 200 characters; a name that no longer fits is left out, and the log says which when Whisper loads. The wake word, its aliases and names that sound like them are never used as hints, so this cannot make the assistant easier to wake by mistake. The hint applies to the assistant's listening, not to dictation, which has its own custom dictionary.

</details>

<details>
<summary><strong>Voice Interface (Advanced)</strong></summary>

**LLM Intent Judge** - Jarvis uses `gemma4:e2b` for intelligent voice intent classification (echo detection, query extraction, stop commands). This model is automatically installed alongside your chosen chat model during setup. The intent judge cannot be disabled but gracefully falls back to simpler text matching if Ollama is unavailable.

**Tool Router** - When `"tool_selection_strategy": "llm"` (the default), Jarvis asks a small LLM to pick which tools are relevant for each query, shrinking the tool catalogue the chat model sees. By default this routing call reuses the intent-judge model, which is small. On Ollama, though, the judge and the router ask for different context sizes, so a shared model is loaded again on every exchange and the router is not warmed at startup; name a dedicated small model with `"tool_router_model": "<name>"` to avoid both. The memory lookup, which reads each question for keywords and dates ("last Thursday"), rides the same model unless `"memory_extractor_model"` names its own (also under **⚙️ Settings → 🧠 Memory & Dialogue**). Small models misread dates, so a stronger model helps there; a name your provider serves (`vendor/model`, or a Claude model ID on Anthropic) sends the question to it. The routing call (and the memory lookup) stops waiting after `"tool_router_timeout_sec"` (15 s by default) of silence from the server, and routing then falls back to keyword matching for that turn (with a large chat model, a request that shares no word with any tool gets only the essential tools and a tool search; a small one such as `gemma4:e2b`, which does not use the tool search, gets the whole list for that turn), so a provider that goes quiet cannot hold the reply for minutes. Lower it if your router model normally answers in a second or two, but keep it above about three times the slower of the two calls, because the memory lookup shares it. Raise it if you pin a large local model for routing, or turn on low-power mode (which skips the warm-up, so the first call has to load the model). Other strategies: `"keyword"` (fast, no LLM; it matches whole English words of the tool descriptions, so a request worded otherwise, or in another language, gets only the essential tools and a tool search), `"embedding"` (nomic-embed-text), `"all"` (no filtering).

**Task-list Planner** - Before the agentic loop, Jarvis runs a short planning pass that decomposes multi-step queries into an ordered list of sub-tasks. For small models (`gemma4:e2b` class), each planned step is directly resolved to a concrete tool call without relying on the chat model to re-plan turn-by-turn. This significantly improves multi-step reliability. Config options:

```json
{
  "planner_enabled": true,          // set to false to disable the planner entirely
  "planner_model": "",              // override which model plans (default: tracks llm_chat_model)
  "planner_timeout_sec": 6.0        // per-call timeout for plan and step-resolver LLM calls
}
```

</details>

<details>
<summary><strong>Small-Model Digest Passes (Advanced)</strong></summary>

Small chat models (~2B, e.g. `gemma4:e2b`) degrade sharply as their prompt grows. Jarvis runs two cheap distil passes to keep the prompt tight:

- **Memory digest** — boils diary + graph recall into a short relevance-filtered note before injecting it as background context.
- **Tool-result digest** — boils a raw tool payload (especially webSearch UNTRUSTED WEB EXTRACT blocks) into a short attributed fact note before it reaches the main reply model.

Both digest passes auto-enable for small models (≤7B) and stay off for large models. For small models, tool-result digest also prevents large fetch_web_page payloads from blowing the context window. Override in `~/.config/jarvis/config.json`:

```json
{
  "memory_digest_enabled": null,          // null = auto-on for SMALL, false to force off, true to force on
  "tool_result_digest_enabled": null,     // null = auto-on for SMALL, false to force off, true to force on
  "llm_digest_timeout_sec": 8.0           // tight ceiling shared by both passes
}
```

Field logs show `🧩 Memory digest: …` and `🧩 Tool digest: …` lines when a pass ran, so you can see when the substrate was replaced.

</details>

## Dictation Mode — Free WisprFlow Alternative

Hold a hotkey to record speech, release to paste the transcription into any app. Works everywhere — your editor, browser, chat, terminal. Completely local, completely free.

<p align="center">
  <img src="docs/img/dictation-history.png" alt="Dictation History" width="400">
  <img src="docs/img/setup-wizard-dictation.png" alt="Setup Wizard - Dictation" width="400">
</p>

| Platform | Default hotkey |
|----------|---------------|
| **Windows** | Ctrl + Win |
| **macOS** | Ctrl + Option |
| **Linux** | Ctrl + Alt |

- 🔒 **100% offline** — your speech never leaves your machine (unlike cloud dictation services)
- 🧠 **Shared Whisper model** — uses the same speech recognition as voice input, no extra memory
- ⚡ **Zero latency startup** — no server round-trip, transcription starts the moment you release
- 📋 **Universal paste** — works in any app that accepts `Ctrl+V` / `Cmd+V`
- 🔇 **Non-intrusive** — main voice listener pauses automatically during dictation
- ✋ **Hands-free mode** — double-tap the hotkey to keep recording without holding; press again or hit Escape to stop
- 🧹 **Filler word removal** — optional LLM-powered cleanup removes "um", "uh", "like", "you know" while preserving meaning
- 📖 **Custom dictionary** — define `"wrong -> right"` replacements for jargon, names, and technical terms
- 📜 **History window** — browse, copy, or delete past dictations from the system tray
- 🎛️ **Easy setup** — configure dictation during the setup wizard or anytime in Settings (hotkey dropdown, filler removal toggle, custom dictionary editor)

Customise the hotkey in Settings or `config.json`:
```json
{
  "dictation_hotkey": "ctrl+alt",
  "dictation_filler_removal": true,
  "dictation_custom_dictionary": [
    "jarvis -> Jarvis",
    "pytorch -> PyTorch"
  ]
}
```

> **Note:** macOS requires Accessibility permissions for the global hotkey. Linux requires X11 (limited Wayland support).

<details>
<summary><strong>Text-to-Speech</strong></summary>

**Piper TTS (default)** - Neural TTS that auto-downloads on first use (~60MB):
- Works out of the box - no setup required
- The voice follows `response_language`: French, Spanish, German, Italian, Dutch, Portuguese, Polish, Russian, Turkish, Chinese and English each have one. Any other language speaks with `en_GB-alan-medium`.
- Fast local synthesis with exact duration tracking

To pick a voice yourself, browse [HuggingFace](https://huggingface.co/rhasspy/piper-voices) and set the path below. It overrides the language, and the file is downloaded on first use if it is not already there:
```json
{
  "tts_piper_model_path": "~/.local/share/jarvis/models/piper/fr_FR-siwis-medium.onnx"
}
```

To have the voice follow the language of each reply, list a voice per language (also under Settings, Piper TTS, Voice per Language). A voice is a Piper voice name or the path of a `.onnx` file, downloaded on first use:
```json
{
  "tts_piper_voices": { "fr": "fr_FR-siwis-medium", "de": "de_DE-thorsten-medium" },
  "tts_piper_model_path": "~/.local/share/jarvis/models/piper/en_GB-alan-medium.onnx"
}
```
- With `response_language` empty, the voice follows the language she heard you speak, on the assumption that she answers in it.
- With `response_language` set, that language decides the voice, whatever you spoke.
- A language you did not list is read with `tts_piper_model_path`, or the built-in voice when that is empty.
- A key is a language: its ISO 639-1 code (`fr`) works for every language, a regional variant (`fr-FR`) counts as its base language, and for the eleven languages named above the language's name (`français`, `French`) works too. Any other language has to be keyed by its ISO 639-1 code (`ja`, `sv`), which is what the speech recogniser reports: with `response_language` empty, a name such as `Japanese` is not recognised.
- Known limitation: the voice is chosen from the language she is expected to answer in, not from the words she writes, and with Piper her instructions also say "Always respond in English". A model that obeys that line answers in English, and the voice you mapped to your language then reads English with its accent. The voice map only helps when the model answers in the mapped language anyway.
- The sentences she says on her own (a confirmation question, a reminder, that she has no answer) are always in French, whatever the voice.

**Kokoro** - more natural neural voice (Kokoro-82M), still real-time on CPU:
```json
{ "tts_engine": "kokoro", "tts_kokoro_voice": "ff_siwis", "tts_kokoro_lang_code": "f" }
```
- Noticeably more natural than Piper while staying fast enough for modest hardware
- Multilingual; non-English voices need `espeak-ng` installed (`brew install espeak-ng` on macOS)
- Model weights download once from Hugging Face (~330MB)

**Kyutai** - the most natural voice (Kyutai TTS 1.6B, English and French), faster than real time on a recent NVIDIA GPU. Requires running from source, a CUDA build of PyTorch (the default `pip install torch` on Windows is CPU only: pick the command that matches your GPU on [pytorch.org](https://pytorch.org/get-started/locally/)), and installing `moshi` by hand: it declares an older `torch` than the CUDA builds used here, so it goes in without its dependencies (`pip check` then reports its declared pins, which is expected):
```bash
pip install einops safetensors sentencepiece "sphn>=0.1.4,<0.2.0"
pip install --no-deps moshi==0.2.11
```
```json
{ "tts_engine": "kyutai" }
```
- Needs an NVIDIA GPU (CUDA) and about 4 GB of free VRAM. There is no CPU mode.
- The model (~4 GB) downloads once from Hugging Face on first use, and each start-up takes tens of seconds while it warms up: Jarvis says "Listening!" once it can speak (or after 60 s).
- Sentences are played as they are synthesised and the next one is prepared while the current one plays: expect about a second before the first sentence is heard, then a short pause between sentences. Kokoro starts a little faster.
- The default voice is a French female voice. To pick another, browse the [voice list](https://huggingface.co/kyutai/tts-voices) and set `tts_kyutai_voice` to a name from it (for example `cml-tts/fr/577_394_000070-0001_enhanced.wav`), or to the path of a `.safetensors` voice file. A local path to anything else (a `.wav` recording, say) is refused rather than sent to Hugging Face.
- Known limitation: only English and French text is read correctly. Any other language is read with the wrong sounds, and the voice follows `tts_kyutai_voice` alone, not `response_language`.
- Credits: the model is by [Kyutai](https://kyutai.org) ([CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and the default voice comes from the [CML-TTS](https://openslr.org/146/) dataset (CC-BY 4.0). Some voices in the list are non-commercial only: read the list's README before using one commercially.

**Talking face** (with Kyutai) - she can speak through a face: a portrait you choose, animated by [Ditto](https://github.com/antgroup/ditto-talkinghead) so that its lips follow her words closely enough to lip-read. It runs on your NVIDIA GPU next to Kyutai. Once Kyutai works from source, install TensorRT and OpenCV by hand (`einops` came with Kyutai). OpenCV stays below 4.12, the last releases that work with numpy 1:
```bash
pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu12==11.4.0.106 "opencv-python-headless<4.12"
```
Then turn it on under **⚙️ Settings → 👤 Visage**, or in `config.json`:
```json
{ "tts_engine": "kyutai", "face_enabled": true, "face_portrait_path": "C:/Users/you/Pictures/portrait.png" }
```
- Restart Jarvis, then open **👤 Show Face** from the tray. The face is drawn only while that window is open and not minimised: close or minimise it and the GPU stops drawing within two seconds. A window left open on a locked screen still counts as open, so close it when you step away.
- It takes about 1.2 GB of VRAM on top of Kyutai's, held while Jarvis runs, whether the window is open or not.
- While the window is open, her voice starts about three quarters of a second later than usual: the lips are drawn from her audio before you hear it.
- The portrait must show one face, seen from the front. `face_framing` picks `head` (the whole head, the default) or `face` (closer).
- The first start downloads about 2.2 GB of model files from Hugging Face (`digital-avatar/ditto-talkinghead`, no token sent) and builds GPU engines for your card, which takes a minute or two. Later starts take 10 to 25 seconds.
- Privacy: the portrait is read on your machine and never copied or sent anywhere. Her audio and the frames stay in memory, and nothing is written to disk.
- If the window shows the drawn face instead of the portrait, the face did not start: the log viewer says why (the voice is not Kyutai, the portrait was not found, a package is missing).
- Known limitation: measured on an RTX 5070 Ti next to Kyutai and Whisper. On a slower card the face skips what it cannot draw in time, and her lips then pause or close while she keeps speaking.
- Licences: Ditto is Apache-2.0. The face detector and landmark model it measures the portrait with (`det_10g.onnx`, `2d106det.onnx`) come from [InsightFace](https://github.com/deepinsight/insightface), which releases its pretrained models for non-commercial research only.

**Chatterbox** - AI voice with emotion control (requires running from source). Not installed by default: `chatterbox-tts` pins `torch==2.6.0`, which conflicts with the newer CUDA torch builds Kokoro uses on recent GPUs. To use it, install it by hand first:
```bash
pip install chatterbox-tts
```
```json
{ "tts_engine": "chatterbox" }
```

Voice cloning with Chatterbox - add a 3-10 second .wav sample:
```json
{
  "tts_engine": "chatterbox",
  "tts_chatterbox_audio_prompt": "/path/to/voice.wav"
}
```

</details>

<details>
<summary><strong>Satellites: talking to it through a small robot</strong></summary>

A StackChan, or any ESP32 board running the open-source [xiaozhi firmware](https://github.com/78/xiaozhi-esp32), can be its ears and mouth elsewhere in the house. The device records, plays, and takes a photo when it is asked to: hearing, thinking, memory and voice stay on this computer, in the same conversation as the microphone and the chat window.

1. Turn on **Satellites** in the settings (`"satellite_enabled": true`) and restart.
2. On Windows, let the local network reach the two ports, from an administrator PowerShell:
   ```powershell
   New-NetFirewallRule -DisplayName "Jarvis satellites" -Direction Inbound -Protocol TCP -LocalPort 8000,8003 -RemoteAddress LocalSubnet -Profile Private -Action Allow
   ```
   If you chose other ports in the settings, because another program holds these, put yours in the rule.
3. Print the address to write into the device: `python -m jarvis.satellite` (with `PYTHONPATH=src` from a checkout). The installed app has no such command, so put the address together yourself: `http://<this computer's address>:8003/xiaozhi/ota/<key>/`, with your configuration port, the key being the one line of `~/.local/share/jarvis/satellite.key`.
4. Write it into the device as its OTA address (`ota_url`), then restart the device.

- The address holds a key. Without it a device gets nothing, and only the local network is let in. The link is not encrypted, so keep it to a network you trust and never forward the ports.
- While you talk to a device, it alone answers. The computer ignores what it hears until the conversation ends, at most 30 seconds after the last word, then answers to the wake word again. You can still tell it to stop what it was saying.
- It does not tell voices apart. Anyone who has the address, or who stands near the device, can talk to it as you do, and approve what a spoken "yes" approves. What cannot be undone still needs a click on the computer.
- "Louder", "speak more quietly", "set the volume to 40" and "what is your volume?" act on the device you are speaking through, when its firmware lets its volume be set (StackChan's does). It goes from 20 to 100%, never lower, so that you can still hear it, and the device keeps the level when it restarts.
- **It looks at what you show it**, when it has a camera: "what is this?", "read this to me", "can you see my keys?". For a gesture ("what am I doing with my arm?") it takes four photos in a row, about one a second; it makes no film. **The chat model looks at them, so with a cloud chat model your photos go to that provider.** It asks before it takes one, and a spoken "yes" or a click is enough. A StackChan plays a shutter sound and shows the photo for six seconds. No copy is kept on this computer, but what it told you of the photo is remembered like the rest of the conversation. It is told not to say who people are. `yuba/outils.md` decides: `- useCamera` under `## Demande` asks, under `## Jamais` it is off, and under `## Libre` it looks without asking: any question put through the robot can then make it take a photo, one where it has just read a web page included.
- **It looks where you say**, when it has a head that turns (StackChan's does): "look to your left", "look up", "look at me", "what is there on my right?". "Look left, then right, and tell me what is there" needs `- useCamera` under `## Libre`: asked first, it takes the photo you said "yes" to and stops there.
- The device speaks with the Piper voice, whichever engine the computer uses. If that voice cannot be loaded, the device says so on its screen and the console says why; restart once it is fixed.
- Reminders and routines are still spoken by the computer.

</details>

<details>
<summary><strong>Location Detection</strong></summary>

Jarvis can provide location-aware responses (weather, local time, etc.) using a local GeoLite2 database — no cloud geolocation services are used.

**IP detection chain** (in order of preference):
1. **Manual IP** — configure `location_ip_address` in settings
2. **UPnP** — queries your local router (no traffic leaves LAN)
3. **Socket heuristic** — determines which interface routes externally (no data sent)
4. **OpenDNS DNS query** — single `myip.opendns.com` lookup to `208.67.222.222` (only external query)

If your ISP uses carrier-grade NAT (CGNAT), Jarvis automatically resolves your true public IP via the same OpenDNS DNS query. This can be disabled:

```json
{
  "location_cgnat_resolve_public_ip": false
}
```

**Setup:** Register for a free [MaxMind GeoLite2](https://www.maxmind.com/en/geolite2/signup) account, download the City database (MMDB format), and save it to `~/.local/share/jarvis/geoip/GeoLite2-City.mmdb`. The setup wizard will guide you through this.

</details>

<details>
<summary><strong>MCP Tool Integration</strong></summary>

Connect Jarvis to external tools via [MCP servers](https://github.com/topics/mcp-server):

```json
{
  "mcps": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_TOKEN": "your-token" }
    }
  }
}
```

**Popular integrations:**
- **Home Assistant** - Voice control for smart home
- **Google Workspace** - Gmail, Calendar, Drive, Docs
- **GitHub** - Issues, PRs, workflows
- **Notion** - Knowledge management
- **Slack/Discord** - Team communication
- **Databases** - MySQL, PostgreSQL, MongoDB
- **Composio** - 500+ apps in one integration

See [full MCP setup guide](#mcp-integrations) below.

</details>

## MCP Integrations

> **Session persistence:** each MCP server is launched once and its stdio session is kept open across tool calls. Stateful servers (e.g. browser automation, where the server owns a long-running Chrome process) work correctly. If you have a server you'd rather not keep resident, set `"idle_timeout_sec": 300` on its config entry and Jarvis will free it after that long without activity. Each server also accepts `"timeout_sec"` (default 120 s), which bounds discovery and every tool call; a call that exceeds it fails as a timeout without retry and the server restarts fresh, so give stateful servers with slow tools a generous value.

<details>
<summary><strong>Home Assistant</strong> - Smart home voice control</summary>

1. Add MCP Server integration in Home Assistant (Settings → Devices & services)
2. Expose entities you want to control (Settings → Voice assistants → Exposed entities)
3. Create Long-lived Access Token (Profile → Security → Create token)
4. Install proxy: `uv tool install git+https://github.com/sparfenyuk/mcp-proxy`
5. Add to config:
```json
{
  "mcps": {
    "home_assistant": {
      "command": "mcp-proxy",
      "args": ["http://localhost:8123/mcp_server/sse"],
      "env": { "API_ACCESS_TOKEN": "YOUR_TOKEN" }
    }
  }
}
```

"Jarvis, turn on the living room lights" / "set bedroom to 72°" / "run good night scene"

</details>

<details>
<summary><strong>Google Workspace</strong> - Gmail, Calendar, Drive, Docs, Sheets</summary>

```json
{
  "mcps": {
    "google_workspace": {
      "command": "npx",
      "args": ["-y", "google-workspace-mcp"],
      "env": {
        "GOOGLE_CLIENT_ID": "your-client-id",
        "GOOGLE_CLIENT_SECRET": "your-client-secret"
      }
    }
  }
}
```
Setup: [taylorwilsdon/google_workspace_mcp](https://github.com/taylorwilsdon/google_workspace_mcp)

</details>

<details>
<summary><strong>GitHub</strong> - Repos, issues, PRs, workflows</summary>

```json
{
  "mcps": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_TOKEN": "your-token" }
    }
  }
}
```

</details>

<details>
<summary><strong>Notion, Slack, Discord, Databases</strong></summary>

**Notion:**
```json
{ "mcps": { "notion": { "command": "npx", "args": ["-y", "@makenotion/mcp-server-notion"], "env": { "NOTION_API_KEY": "your-token" } } } }
```

**Slack:**
```json
{ "mcps": { "slack": { "command": "npx", "args": ["-y", "slack-mcp-server"], "env": { "SLACK_BOT_TOKEN": "xoxb-...", "SLACK_USER_TOKEN": "xoxp-..." } } } }
```

**Discord:**
```json
{ "mcps": { "discord": { "command": "npx", "args": ["-y", "discord-mcp-server"], "env": { "DISCORD_BOT_TOKEN": "your-token" } } } }
```

**Databases:** [bytebase/dbhub](https://github.com/bytebase/dbhub) (SQL), [mongodb-mcp-server](https://github.com/mongodb-js/mongodb-mcp-server) (MongoDB)

</details>

<details>
<summary><strong>Composio</strong> - 500+ apps in one integration</summary>

```json
{
  "mcps": {
    "composio": {
      "command": "npx",
      "args": ["-y", "@composiohq/rube"],
      "env": { "COMPOSIO_API_KEY": "your-key" }
    }
  }
}
```
Get API key at [composio.dev](https://composio.dev)

</details>

## Troubleshooting

<details>
<summary><strong>Common issues</strong></summary>

**First startup takes a bit** - Jarvis pre-warms the Whisper, chat, intent-judge and tool-router models, and waits for the voice to warm up, before announcing "Listening!" so the first engagement feels instant. This adds a few seconds on cold start, tens of seconds with Kyutai, and is bounded at 60 s. If Ollama is slow, Jarvis will start listening anyway and load the models on demand. Enable **Low Power Mode** in Settings to skip LLM startup warmup.

**First startup downloads the speech model** - On the very first launch Jarvis downloads the Whisper model (up to ~3 GB depending on the chosen size) and shows progress lines (`⬇️ Downloading … X/Y MB · rate`) in the log. A slow connection keeps printing progress as long as data flows. An interrupted download resumes where it stopped on the next launch.

**Jarvis doesn't hear me** - Check microphone permissions, speak clearly after "Jarvis". If the log says `Microphone not connected` or `Microphone lost`, Jarvis cannot find the microphone chosen in Settings (unplugged, or not connected yet) and is waiting for it rather than recording from another one: plug it in and it starts listening within a few seconds (up to 15 once it has waited a minute), no restart needed.

**Jarvis stops waiting before you ask** - When you say only its name, it waits for your question: you have 6 seconds to begin, counted from the end of its name, the moment it takes to make the name out included. Then it goes back to waiting for its name (`💤 Nothing after the wake word`). If you like to take your time, raise **⚙️ Settings → ⏱️ Timing & Windows → Wait for a Question**. While it waits, anything said in the room counts as your question.

**A follow-up right after a reply goes unanswered** - If the console shows `🔇 Heard (echo)`, Jarvis took your words for its own voice coming back. This can happen when you answer quietly the instant it stops speaking, with mostly its own words, or, when echo cancellation could not take its voice out of the microphone (switched off, the Chatterbox voice, a microphone format it cannot clean), with a short word said over its last word or just after it. Speak up a little, say a few more words, wait a moment after it finishes, or start with "Jarvis", which gets it answered unless its reply had just said its own name or a word it can mistake for it (common words such as "jours" or "chairs" among them). If it shows `🔇 Heard (not speech)`, it took your words for text the speech recogniser makes up out of silence: a short thanks or greeting right after a reply can read like that, more so when it repeats the reply's own words. Say a few more words of your own, or start with "Jarvis". If it shows `🔇 Heard (not to her)`, Jarvis took your words for words to someone else: a guest in the room, someone on a call, the people watching your stream. Say its name with the follow-up and it is answered.

**Not sure what is running** - Open the tray menu and click **🩺 Runtime Status**. It shows whether Jarvis is listening, whether Low Power Mode is active, whether Ollama is needed/running, which models are configured, and how many MCP servers are enabled.

**Responses are slow** - Ensure you have enough VRAM (8GB+ for default model; see System Requirements for other models)

**Mac gets warm while Jarvis is active** - Enable **⚙️ Settings → ✨ Features → Low Power Mode**. This keeps voice recognition ready while avoiding background LLM warmup and shortening Ollama's idle residency window.

**Need to cool down immediately** - Use the tray action **⚡ Stop Now (Skip Diary)**. It stops the voice daemon without running the final diary LLM pass. Regular **Stop Listening** still saves the diary before shutdown. Pick one or the other: once a stop is under way the tray shows **⏳ Stopping…** and both are greyed out until it finishes.

**Mac is still warm after quitting** - If Jarvis starts Ollama for you, quitting Jarvis also stops that owned Ollama runtime. If Ollama was already running before Jarvis opened, Jarvis leaves it running so it does not interrupt your other local AI tools.

**Windows: App won't start** - Extract full zip first, check Windows Defender

**macOS: "App can't be opened"** - Right-click → Open, or System Settings → Privacy & Security → Allow

**Linux: No tray icon** - `sudo apt install libayatana-appindicator3-1`

**Jarvis keeps deflecting on questions it answered before** - small models can record their own past failures into the diary, which then primes future sessions to repeat them. New writes are scrubbed automatically; to clean historical entries, open the Memory Viewer, switch to the Diary tab, and click **Clean up deflection narration** in the sidebar Maintenance section. Only sentences that narrate the assistant's failures are removed; the rest of each entry stays.

</details>

## For Developers

<details>
<summary><strong>Running from source</strong></summary>

```bash
git clone https://github.com/Hocsman/jarvis.git
cd jarvis

# macOS
bash scripts/run_macos.sh

# Windows (install Micromamba first: winget install --id Mamba.Micromamba -e)
powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1

# Linux
bash scripts/run_linux.sh
```

Running from source enables Chatterbox TTS (AI voice with emotion/cloning), Kyutai TTS (the most natural voice, NVIDIA GPU) and the talking face that goes with it. Piper TTS works in both bundled and source modes.

Run from source, the desktop app picks up new code by itself: when a commit lands in the checkout (a pull, a merge, a branch switch), it restarts Jarvis once it has had nothing to do for a minute and nothing has been heard, so a fix you pull is live without a manual restart. Changes to the desktop app itself, or to `requirements.txt` (a restart installs nothing), still need the app relaunched; a notification says when. Nothing restarts while git is in the middle of a rebase or a merge. Switch it off with **⚙️ Settings → ✨ Features → Restart on New Code** (`restart_on_new_code`).

</details>

<details>
<summary><strong>Privacy hardening</strong> (stay 100% offline)</summary>

```json
{
  "web_search_enabled": false,
  "wikipedia_fallback_enabled": false,
  "brave_search_api_key": "",
  "agenda_source": "",
  "mcps": {},
  "location_auto_detect": false,
  "location_cgnat_resolve_public_ip": false,
  "location_enabled": false,
  "update_check_enabled": false
}
```

`update_check_enabled` stops the installed desktop app from asking GitHub for new releases when it starts (**⚙️ Settings → ✨ Features → Check for Updates at Startup**). **Check for Updates** in the tray menu still works when you ask. When you do update, the installer is checked against the release's `SHA256SUMS.txt` before it runs and is discarded if it does not match.

Verify: `sudo lsof -i -n -P | grep jarvis` (should only show 127.0.0.1 to Ollama)

</details>

<details>
<summary><strong>Web search fallback chain</strong></summary>

When DuckDuckGo is rate-limited or returns nothing fetchable, Jarvis walks
a small fallback chain before giving up rather than confabulating:

1. **Brave Search** — opt-in, requires `brave_search_api_key`. Free tier:
   2,000 queries/month. Get a key at
   [api.search.brave.com](https://api.search.brave.com/app/keys).
2. **Wikipedia** — zero-config, on by default, uses the Wikipedia host
   matching the language Whisper heard the utterance in (so a
   Turkish question gets a Turkish answer). Disable with
   `wikipedia_fallback_enabled: false`.
3. **Honest failure** — if every provider fails, the reply tells you the
   search was blocked rather than making something up.

The whole chain is bounded by a ~20s wall-clock deadline so a stalled
provider can't run out the voice-assistant latency budget.

</details>

## Privacy & Storage

- **100% offline** - No cloud services required
- **Auto-redaction** - Emails, tokens, passwords automatically removed
- **Local storage** - Everything in `~/.local/share/jarvis`
- **No record of what it read** - The action log has no column for tool output, structurally. A log that kept results would accumulate the contents of every page fetched and every file opened, somewhere you read casually
- **No record of what you said in the timing log** - The latency journal has no free-text column either: durations, counts and model names only
- **A cloud model only if you pick one** - With the default Ollama nothing leaves your machine. Choosing a hosted provider (an OpenAI-compatible endpoint such as OpenRouter, or Anthropic) sends your conversations there, after auto-redaction, and the photos you let a small robot take, as they are; small roles you pin to a local model stay local. The tray menu and the icon's tooltip always say where the conversation goes
- **Claude Code, off by default** - Handing a project to Claude Code sends the task and the code it reads to Anthropic. Nothing reaches it until you name a projects folder (`claude_code_projects_dir`)
- **Your projects' history, read locally** - Naming that folder also lets her read what changed in your projects from git. Only commit titles, file names and dates reach the chat model, never a file's content, a commit's author or the folder's path
- **Your agenda, off by default and read-only** - Nothing reads your calendar until you name a file or a private iCal address (`agenda_source`). Only the time, title and place of the events you ask about reach the chat model, after you say yes; with an address, each reading is one HTTPS request to the host that holds your calendar. An `.ics` file keeps the reading entirely on your machine
- **No proxy hunt on your network** - The dashboard and the Memory Viewer show pages from your own machine, and the app's windows skip the system's automatic proxy detection, which would otherwise ask your network for a `wpad` proxy the first time the Memory Viewer opens. Behind a corporate proxy nothing changes, since these pages never go through one. The packaged macOS app opens the Memory Viewer in your browser, which follows its own settings
- **Talking face, on your machine** - The portrait you animate is read locally and never sent anywhere, and its frames live only in memory. Turning the face on downloads its model files once from Hugging Face
- **Satellites, off by default** - No port is open until you turn them on. Then a voice device of your local network that holds the key can talk to it. What the device hears is turned into text on this computer and the sound goes no further, but it crosses your network unencrypted, as does a photo you let it take. The text and the photo are treated like any question you ask, so with a cloud chat model they go to that provider
- **Meals logged with an earlier version stay where they are** - Yuba keeps no meal log. A database from an earlier version may still hold a `meals` table: nothing reads it, and its rows stay until you remove them (`sqlite3 ~/.local/share/jarvis/jarvis.db "DROP TABLE meals"`). A line naming `logMeal`, `fetchMeals` or `deleteMeal` in `outils.md` or in a routine does nothing; the routine's journal says the tool is missing
- **Permissions are yours to set** - `~/.local/share/jarvis/yuba/outils.md` lists your own tools by name, in three sections you move lines between. Written once, never rewritten. A tool that appears later falls back to the risk it declares, so a read runs and anything else asks

## License

- **Personal use**: Free forever
- **Commercial use**: [Contact us](mailto:baris@writeme.com)
- **Origin**: a fork of [isair/jarvis](https://github.com/isair/jarvis) by Baris Sencan, under the same licence (see [LICENSE](LICENSE))

## Support

[Report issues](https://github.com/Hocsman/jarvis/issues) · [Sponsor](https://github.com/sponsors/isair)
