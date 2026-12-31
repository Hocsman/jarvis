# Desktop App Specification

This document outlines the architecture and behavior of the Jarvis Desktop App - a cross-platform PyQt6 system tray application that provides a graphical interface for the Jarvis voice assistant.

## Overview

The desktop app is a **separate package** from the core `jarvis` module. It depends on `jarvis` for assistant functionality but `jarvis` has no knowledge of or dependency on the desktop app. This separation allows:

- Running Jarvis headless (CLI/daemon only)
- Building alternative UIs (web, mobile) without modifying core logic
- Keeping PyQt6 dependencies isolated from the core package

The direction is one-way and checked: `tests/test_jarvis_does_not_import_desktop_app.py` parses every module under `src/jarvis` and fails on any import of `desktop_app`, including one inside a function. What both sides need belongs to `jarvis`, and the desktop app imports it from there. The assistant's state (what it is doing right now) is the standing example: it lives in `src/jarvis/state.py` (see `src/jarvis/state.spec.md`), the voice pipeline publishes it, and the desktop app only reads it.

## Package Structure

```
src/desktop_app/
├── __init__.py          # Re-exports main() as the entry point
├── app.py               # JarvisSystemTray, windows, startup flow
├── splash_screen.py     # Animated startup splash
├── setup_wizard.py      # First-run setup wizard
├── settings_window.py   # Auto-generated settings UI from config metadata
├── face_widget.py       # The face window: the drawn face, or her talking face (see Face below)
├── talking_face.py      # Her talking face's frames, read from jarvis and painted
├── orb/                 # State-driven orb window and widget (see Orb below)
├── themes.py            # Qt stylesheets and color palette
├── diary_dialog.py      # End-of-session diary update dialog
├── chat_window.py       # Text chat interface (see chat_window.spec.md)
├── memory_viewer.py     # Flask-based memory browser
├── dashboard/           # The dashboard window's bridge and page (the page ships as data, see Packaging)
├── updater.py           # Update checking logic
├── update_dialog.py     # Update notification dialogs
└── desktop_assets/      # Icons and images
```

## Startup Flow

The startup sequence ensures a smooth user experience even when dependencies (like Ollama) aren't ready.

```mermaid
flowchart TD
    A[Launch App] --> B[Single Instance Check]
    B -->|Already Running| B2[Show Conflict Dialog]
    B2 -->|User: Exit| Z[Exit]
    B2 -->|User: Kill Existing| B3[Terminate Old Instance]
    B3 --> B4[Retry Lock]
    B4 -->|Failed| Z
    B4 -->|OK| C
    B -->|OK| C[Show Splash Screen]
    C --> D{Setup Completed Before?}
    D -->|No| E[Show Setup Wizard]
    D -->|Yes| PR{Ollama in use?}
    E --> PR
    PR -->|No, OpenAI-compatible| M[Initialize Tray]
    PR -->|Yes| F{Ollama Running?}
    F -->|No| G[Auto-Start Ollama]
    G --> H[Wait for Ollama]
    H --> I{Started?}
    I -->|No, Timeout| J[Continue Anyway]
    I -->|Yes| K[Check Model Support]
    F -->|Yes| K
    J --> K
    K -->|Unsupported| L[Show Warning Dialog]
    K -->|OK| M[Initialize Tray]
    L --> M
    M --> N[Start Daemon Thread]
    N --> O[Close Splash]
    O --> P[Enter Qt Event Loop]
```

### Key Startup Features

1. **Splash Screen**: Shows immediately to provide visual feedback while loading. It stays hidden throughout the unreachable-server warning and any setup wizard opened from that warning, then resumes when startup continues (whether the wizard is accepted or cancelled).
2. **Provider-aware Ollama gating** (`_ollama_runtime_flags` in `app.py`): The Ollama server-start and model-verification steps run only when a local provider actually uses Ollama. A pure OpenAI-compatible setup (chat and embeddings both remote) skips them entirely. An Anthropic setup keeps the server for embeddings, which Anthropic does not serve. `get_required_models()` is provider-aware, so model verification pulls exactly the models that run locally: chat + intent-judge when chat is on Ollama, the embedding model when embeddings are on Ollama, and, on a remote chat provider with embeddings on Ollama, the small roles' local tags (a local intent judge, tool router or planner model is kept and runs there). When chat is on Ollama, a missing model opens the setup wizard; when chat is remote, a missing embedding or small-role model surfaces a clear non-blocking instruction with the `ollama pull` line (memory search falls back to keyword matching and the small roles to their fallbacks until it is pulled). The unsupported-chat-model check runs only on the Ollama chat path. `should_show_setup_wizard()` returns False for a remote chat provider (OpenAI-compatible or Anthropic).
3. **Ollama Auto-Start**: When Ollama is in use and not running, automatically starts it (up to 15s wait). The desktop app records ownership only for an Ollama runtime it launches in this session. On app exit, it stops that owned runtime and leaves any pre-existing user-managed Ollama process running.
3a. **OpenAI-compatible reachability check** (`_check_openai_compat_reachable` in `app.py`): Jarvis cannot start a third-party server the way it starts Ollama, so on a pure OpenAI-compatible setup it checks the server answers `GET /v1/models` and, if not, shows a one-off warning naming the address (never the API key) and pointing to Settings, then continues. The user only otherwise discovers a down server when their first request fails.
4. **Single Instance Lock**: Prevents multiple copies from running simultaneously. If another instance is detected, shows a dialog offering to close the existing instance and start fresh.
5. **Crash Detection**: Detects previous crashes and offers to submit bug reports

## Main Components

### JarvisSystemTray

The central controller that manages:

- **System tray icon** with context menu
- **Daemon lifecycle** (start/stop the Jarvis voice assistant)
- **Window management** (log viewer, memory viewer, face window)
- **No proxy for the web views**: before it builds any window, Qt is given no proxy and no system lookup (see Memory Viewer, "No proxy lookup")
- **Update checking** on startup (switchable off with `update_check_enabled`) and on-demand
- **Restarting for new code**: run from a source checkout, the daemon is restarted on a new commit once nothing is in hand (switchable off with `restart_on_new_code`, see "Restarting for New Code")
- **Runtime diagnostics** (`🩺 Runtime Status`): shows whether the assistant is listening, the daemon mode/PID, whether Low Power Mode is active, whether Ollama is needed/running, whether Jarvis owns the current Ollama runtime, active chat/embedding models, and configured MCP server count. The dialog is informational and never starts or stops services.
- **Fast stop** (`⚡ Stop Now (Skip Diary)`): available only while the daemon is running and no stop is in progress (see Stopping under Daemon Integration). It stops the voice daemon without the final shutdown diary LLM pass so local model resources are released quickly. Normal `⏸️ Stop Listening` still performs the shutdown diary save.
- **Where the conversation goes**: a line under the status line and the icon's tooltip say who receives the conversation off this machine, or that it stays home (see "Where the Conversation Goes").

### Windows

| Window | Purpose |
|--------|---------|
| **LogViewerWindow** | Real-time log output from the daemon, with "Report Issue" button |
| **MemoryViewerWindow** | Web-based memory browser (Flask server) |
| **FaceWindow** | Her talking face while a renderer draws one, and otherwise an animated face that follows the assistant's state (idle, listening, thinking, speaking, dictating); see Face below |
| **SettingsWindow** | Auto-generated config editor with tabbed categories |
| **SetupWizard** | First-run configuration (Ollama, models, profile) |
| **DictationHistoryWindow** | Scrollable list of past dictations with copy/delete/clear actions |
| **ChatWindow** | Text chat interface alongside voice; shares one conversation with the voice path and is enabled only while the daemon is running (see `chat_window.spec.md`) |
| **DashboardWindow** | The HUD dashboard: a web page driven over a `QWebChannel`, and the window the app starts with (see Dashboard below) |
| **OrbWindow** | Frameless, translucent, always-on-top orb driven by the assistant's state; toggled from the tray or with `Ctrl+Shift+J` (`Cmd+Shift+J` on macOS) |

### Dashboard

`DashboardWindow` (`dashboard_window.py`) hosts the HUD page `dashboard/index.html` in a `QWebEngineView`. `DashboardBridge` (`dashboard/bridge.py`) is registered on a `QWebChannel` as `window.jarvis` and carries everything the page shows: system stats, the voice state (orb accent and status line), the weather when location is enabled, and the chat. The window is created lazily and is what the app opens at startup; the tray's `🖥️ Dashboard` action raises it. Its view, like the memory viewer's, has no proxy (see Memory Viewer, "No proxy lookup"): a remote page or resource added to the dashboard would ignore the system's proxy.

**Where it can be shown.** A web view needs QtWebEngine, and QtWebEngine crashes the app the moment a view is shown inside a frozen macOS bundle. The memory viewer falls back to the system browser there; the dashboard cannot, because its channel to the bridge exists only inside this process. `_dashboard_available()` is therefore false without WebEngine and in a frozen macOS build. In that case the tray has no `🖥️ Dashboard` action, `show_dashboard()` does nothing, and the app starts with the floating orb instead.

**Its own page only.** Qt hands the channel's transport to whatever document the view shows, so any page there reaches the bridge: a page that can call `submitQuery` drives the daemon and its tools, and one that can call `openSettings` opens the settings window. The view therefore shows `dashboard/index.html` and nothing else. Its page (`_DashboardPage`) accepts a navigation, in any frame, only when it lands on that file (whatever its query or fragment) or on one of Qt's internal `about:` states. It refuses every other one, a loopback address included, and logs the refusal with the address's scheme and host alone. A link or file dropped on the view navigates nothing: the page's `NavigateOnDropEnabled` is off.

**Settings.** The gear in the page's top bar opens the settings window, the same one as the tray's `⚙️ Settings`, with the same offer to restart once it is saved. The page calls the bridge's `openSettings`, and once that call has returned the bridge calls the tray's `show_settings`, which it was handed when the window was built: the settings window runs modally, so it does not open inside the page's call. A bridge built without it does nothing.

**System stats.** The stats card shows what the bridge reads every 2 seconds, and again when the card's ⟳ is clicked: the processor and memory load and the disk used (`psutil`), and the graphics card. The reading runs on the bridge's timer, on the window's (GUI) thread. The graphics card is read through NVML, the monitoring library the NVIDIA driver installs beside itself (`dashboard/gpu.py`), called through `ctypes`: no package of its own, and nothing leaves the machine. On Windows the library is loaded by its full path in the driver's folders (`System32`, then `NVIDIA Corporation\NVSMI`) and never searched for by name, since a copy planted on the way would be loaded into the app. On Linux it is loaded by the name the driver installs it under (`libnvidia-ml.so.1`); elsewhere there is none. Two rows show the card:
- **Carte graphique**: the load of the busiest card, which is the share of NVML's last sample period in which a kernel ran. Its tooltip says it is the busiest card's load.
- **Mémoire vidéo**: the video memory in use and the total across every card, in gibibytes written `Go`, with the share in use as the bar and in its tooltip. In use leaves out what the driver reserves, as `nvidia-smi` and the Windows Task Manager count it; a driver older than 510 cannot tell them apart and counts it in.

With no card to read, the bridge sends `gpu: null` and both rows show placeholders that claim nothing (`--%`, `-- Go`, empty bars), never a 0, and their tooltip says that no NVIDIA card can be read. There is no card to read:
- on a machine where the driver's library cannot be loaded or opened (no NVIDIA driver: another vendor's card, macOS). It is not asked again until the app restarts, since the driver it lacks does not appear while the app runs;
- when the driver sees no card;
- for a tick in which the driver fails to list the cards or a card fails to answer. The next tick asks again;
- when the cards report no memory, since a share of nothing would be made up.

A failure there never holds back the other stats.

**Weather.** There is weather to fetch when location is on and a city is known: `weather_city`, or, when that is empty, the city the location lookup finds (see `location.spec.md`). That lookup may reach the network, so the bridge runs it when it is built and again only when a setting it depends on has changed: location on or off, the IP address, auto-detection, the CGNAT resolution or the cache time.

The bridge reads the settings when it is built and again each time they are saved. The tray calls the window's `reload_settings` in two cases:
- once the settings window closes after a save, which is after the user dismisses its "Saved" message; a cancelled settings window saved nothing and changes nothing;
- once the setup wizard closes, finished or cancelled, since its pages save as they go.

The tray does this whether or not a daemon runs: the dashboard lives in the tray's process, so the offer to restart has nothing to do with it. When the saved settings change what the weather would be asked for:
- The page is handed an empty reading (`{}`), which puts the weather card and the top-bar chip back to their placeholders. The reading they showed answers the old settings, and the new one may never come (a misspelt city, the network down).
- A fetch still on its way is no longer wanted. The fetcher asks before each of its two requests (the city to the geocoding service, then its coordinates to the forecast), so it sends nothing more. A request already sent completes, its reading is dropped when it comes, and it does not hold back the fetch for the new settings.
- Location turned off, or no city left known, stops the 10-minute weather timer, so the city is no longer sent to Open-Meteo, and `weatherAvailableChanged` tells the page there is no weather.
- Location turned on, or another city or response language, fetches at once and restarts the timer.

Saved settings that leave the weather as it was change nothing: no lookup, no fetch, nothing sent to the page. A new response language while location is off is one of those.

The bridge announces every change of `weatherAvailable` with `weatherAvailableChanged`, which updates the page's copy of the property (`QWebChannel` updates a property only through its notify signal). The card and the chip show a reading only once one has been fetched. Until then, and whenever there is no weather to fetch, they show placeholders that claim nothing: `--°C`, `—`, a thermometer, `--%`, `-- km/h`. Each reading is drawn over the placeholders, so a field it lacks shows its placeholder rather than an older value. A figure Open-Meteo does not send is left out of the reading (`utils/weather_now.py`), never shown as 0, and an answer with no current conditions is no reading at all.

**Chat.** The page's `submitQuery` reaches the daemon through a submit hook that the tray wires when a daemon starts, clears when it stops or dies, and pushes to the window on every lifecycle change (`_set_chat_daemon_status`), so a dashboard opened before the daemon starts and one opened after it behave the same. With no hook wired the bridge answers with a local preview line and nothing is sent. The route depends on where the daemon runs:

- **Subprocess mode**: the hook writes a `__CHAT_QUERY__:` line to the daemon's stdin. The daemon's `__CHAT__:` lines come back through `_on_chat_ipc_line`, which feeds the dashboard as well as the chat window.
- **Bundled mode**: the hook calls `jarvis.daemon.submit_text_query` with `on_start`, `on_token`, `on_stage`, `on_complete` and `on_busy`. The daemon calls back from its worker thread, so each event is rewritten as the `__CHAT__:` line the subprocess bus would have carried and emitted through a `ChatIpcSignals`, which queues it onto the Qt main thread; the dashboard then parses it as it parses a subprocess line. These events reach the dashboard alone. The chat window keeps calling the daemon with its own callbacks, and a reply it had also been handed as an event would show twice once it seeds its transcript from the dialogue memory on first show. The two windows share the daemon's one dialogue memory, not each other's transcript.

A Claude Code report (`delegation_done`) reaches the dashboard on either route and is added to its transcript as a reply bubble without settling anything: a task typed in the dashboard is never spoken, and this is where its report is read.

Nothing on this route logs the query text: the `start` event carries the redacted query, and the debug lines name no message.

**Controls.** Every control on the page is a `<button>`, and each one either acts or is disabled: nothing points and does nothing. A disabled button is dimmed, keeps the default cursor, does not light up on hover, and reads as unavailable to assistive technology.

| Control | What it does |
|---------|--------------|
| ⚙️ (top bar) | Opens the settings (see Settings above) |
| ⟳ on Stats Système | Calls `refreshStats`: a reading now instead of at the next 2-second tick |
| ⟳ on Météo | Calls `refreshWeather`, which fetches the weather again. One fetch runs at a time for the same settings: a click, or the 10-minute tick, while one is on its way starts nothing more, and a failed fetch does not hold back the next. The button is enabled only while the bridge's `weatherAvailable` is true (see Weather above), since with no weather to fetch the slot does nothing: it starts disabled, takes the bridge's value once the page has wired the bridge, and follows each `weatherAvailableChanged`. While it is disabled its tooltip says the weather is unavailable because location is off or no city is known |
| ⌨️ | Puts the cursor in the message field; it never reaches the bridge |
| ➤, or Enter in the message field | Sends the message (see Chat above) |
| 🗑️ Effacer | Empties the transcript on the page and nothing else. The dialogue memory belongs to the daemon and voice shares it, so a click here never touches it: the page leaves a line in the emptied transcript saying that only the display was cleared and that Yuba still follows the conversation. A reply still being written stays, below that line |
| 📷, 🎙️, ⬇️ Exporter | Disabled: there is no camera, no mic button and no export behind them. The 🎙️ tooltip points to the wake word, which is how she is spoken to |

### Orb

`src/desktop_app/orb/` renders an icosphere whose colour, intensity and surface motion follow the assistant's state (`OrbState`: IDLE deep blue `#1a3a5c`, LISTENING cyan `#00d4ff`, THINKING amber `#ff9500`, SPEAKING warm white `#e8f4ff`, plus a transient ERROR overlay in red `#ff3838`), eased through `StateController` with a 250 ms minimum cubic transition; the ERROR overlay fades over 800 ms and returns on its own to the state that was active before it. It draws with QPainter at 60 FPS: a stack of four halos, the shaded body, the wireframe displaced by two octaves of deterministic pseudo-noise so the surface breathes, a red and a blue rim in the active states, particles orbiting on the clock (`ui.orb_particles_enabled`), and a key-light highlight.

The orb listens to nothing. It has no audio input, takes no audio source as an argument, and the package exposes no audio API: a frame is a function of state and time only, so the orb renders the same whether the daemon runs in the same process, in a subprocess, or not at all. The widget renders only while it is on screen (`pause_rendering` / `resume_rendering`), and its clock restarts on resume so a transition in flight never jumps.

Two hosts embed it. `OrbWindow` is the floating instance: frameless, translucent, always on top and draggable; built at startup with a provider that reads the shared `JarvisState` (see Assistant State below), shown at launch only when the dashboard is unavailable (see Dashboard; the dashboard draws its own canvas orb from the same state), and otherwise toggled from the tray action `🟠 Toggle Orb` or the hotkey `Ctrl+Shift+J` (`Cmd+Shift+J` on macOS: a global pynput hotkey, disabled on macOS 26+ where pynput crashes the process, and a window-scoped Qt shortcut that works while the orb has focus). Hiding the window pauses the widget; showing it resumes it. `ChatWindow` embeds its own instance in the introductory panel that only an empty conversation shows, drives it through `set_state` (THINKING while a query is in flight, IDLE otherwise), pauses it the moment a message lands or the window hides, and resumes it when the window shows with an empty transcript (see `chat_window.spec.md`).

### Face

`FaceWindow` (`face_widget.py`) opens from the tray action `👤 Show Face`, which also restores it when it is minimised, and only from there: with the talking face enabled or not, it never opens by itself. It shows one of two faces, never both.

- **Her talking face**, while a renderer draws one (`src/jarvis/output/face/face.spec.md`): the frame `read_face_frame()` returns, imported from `jarvis`, scaled to fit the window with its proportions kept and centred on black. The window shows a frame for as long as it is less than three seconds old, and goes back to the drawn face once it has none that recent. A live renderer's newest frame is never older than its delay, the hold after a cut included (`face.spec.md`, "Interrupting"), except while Ditto catches up after the GPU was taken elsewhere for a moment (`face.spec.md`, "Failure"): her last frame stays through that, so she freezes for a moment rather than giving way to another face. An older frame, or none, is what a renderer that is not running, has failed, has stopped or has hung looks like from here. A frame it drew before it last rested is never shown: the renderer withdraws its frames when it rests (`face.spec.md`, "Watching and resting").
- **The drawn face** otherwise: the low-poly face that follows the assistant's state (see Assistant State).

A read that fails counts as no frame: it runs in a Qt slot, where an exception would end the whole app, so the window stays up, shows the drawn face and logs the failure once.

**Reading is watching.** While the window is on screen, which means shown and not minimised, it reads a frame sixty times a second, so each frame shows within a refresh of its moment. Hidden or minimised, it reads nothing. A window left open on a locked screen or on another desktop is still on screen. Each read is the heartbeat that tells the renderer someone is watching (`face.spec.md`, "Watching and resting"), so within two seconds of the window leaving the screen the GPU rests and her voice is no longer held back for the face.

**Nothing is kept.** The window holds the frame on screen in memory and writes nothing anywhere: no frame, no recording.

`talking_face.py` holds the view that reads and paints the frames. It imports from `jarvis` the reader `face.spec.md` puts there for a front end, and nothing of the renderer. It imports it on the first read, so importing the desktop app's modules, as the settings window does, loads no numpy (`tests/test_dictation_hotkeys_stay_light.py`).

### Assistant State

The orb, the dashboard and the face show what the assistant is doing by reading the shared `JarvisState` through `get_jarvis_state()`, both defined in `src/jarvis/state.py` and imported from `jarvis` (`src/jarvis/state.spec.md` owns the contract: the values, who publishes each, and the file that carries it between processes). The desktop app reads it by polling and never subscribes, because the daemon publishes from its own threads, and from another process in a development checkout.

- The floating orb's `StateController` polls a provider each frame.
- The dashboard bridge polls at 5 Hz and maps the value to the HUD orb's accent and label.
- The drawn face polls each frame.

The desktop app publishes one value itself: `ASLEEP`, when the daemon stops and while the setup wizard is open, so nothing looks ready while nothing is listening. It defines no state of its own.

### Where the Conversation Goes

The tray says, unasked, where what is said to her leaves the machine for: a line in its menu, just under the status line, and the same words in the icon's tooltip. The conversation is his words, the photos she takes through a small robot, what she knows of him and her replies, as they travel to the chat model, the embedding model and the Ollama server the auxiliary and private contexts use. The tray reads that from the settings through `conversation_destination` (`jarvis.llm`, see `llm.spec.md`), which asks nothing of the network: loading the settings may check whether local Ollama answers, as every settings load does, and that answer never changes the line. The line holds whether she is listening or stopped; the status line beside it says which.

Stopped, the line says what her next start will read. While she listens it names every receiver of what the settings said at her start and of what they say now, and says home only when both readings do. She reads her settings once, as she starts, but the tray's reading at a start may come a few seconds before hers, and the Memory Viewer's passes (diary import, consolidation, summary rewrites) read the settings when they are clicked. So settings saved without the restart Settings offers add their receivers to the line at once, and the receivers of her start leave it only once she has stopped.

| Settings | Menu line | Tooltip |
|---|---|---|
| Chat on the Anthropic provider | `☁️ Conversation → Anthropic` | `Jarvis: conversation → Anthropic` |
| An endpoint at an address off home | `☁️ Conversation → <host>` | `Jarvis: conversation → <host>` |
| Several of them | every name once, the chat's first, separated by commas | the same |
| Every endpoint on this computer (a loopback address, a `localhost` name) | `🏠 Conversation stays on this computer` | `Jarvis: conversation stays on this computer` |
| Every endpoint on this computer or its network | `🏠 Conversation stays on your network` | `Jarvis: conversation stays on your network` |
| Settings that cannot be read | `❔ Conversation: destination unknown` | `Jarvis: conversation destination unknown` |

- **Never home on a guess.** Settings the loader rejects (a value it cannot convert) say so rather than show the last answer or claim home; the debug line names the kind of error, never its message, which may quote a value. A `config.json` that is not valid JSON reads as the defaults, for the line as for her. An address that is not `http` or `https`, or has no host to read, is named as `an unreadable address`: the backends send nothing there, and a key pasted into a URL field is never shown as a host. The host is read as `requests` will reach it (`endpoint_host`, see `llm.spec.md`), so an address it would send elsewhere than it appears to name, such as `http://evil.example\@127.0.0.1:1234`, is unreadable too, never home.
- **Addresses, not intentions.** Home is an address `is_local_endpoint` recognises. A server there that forwards elsewhere (a gateway, a tunnel) still reads as home, and so does an address reached through a proxy set for this machine (`HTTP_PROXY`, the system proxy): the line says what the addresses say.
- **Only the conversation.** Tools that reach the web when he asks for them (web search, page fetches, weather, the calendar, Claude Code, MCP servers) and the update check are not in it.
- **When it is read.** When the menu is built and each time it opens, when Settings or the setup wizard has saved (a cancelled wizard may have saved some pages), when a start fails, and when the daemon's status line changes (a start, a stop). The line is not clickable.
- A change of what it says leaves a debug line (`desktop`), and only a change.

### Tray Menu: GPU Library Recovery (Windows)

`cuda_recovery.py` exposes the `🎮 Reinstall GPU libraries` action. The tray adds it only when running on Windows, an NVIDIA driver is detected (`%SystemRoot%\System32\nvcuda.dll` exists), and the bundled `install_cuda.ps1` script is on disk. Clicking it confirms with the user, then re-runs `install_cuda.ps1` via `ShellExecuteW` with the `runas` verb so UAC elevates the process before it writes into `Program Files\Jarvis\cuda`. This is the only user-facing recovery path when the original Inno Setup install of cuBLAS/cuDNN fails — the installer's own task fires once per install and the script's marker file used to make subsequent reinstalls skip the CUDA step. The runtime probe in `jarvis.listening.listener._print_cuda_unavailable_hint` points users at this action by name when it falls back to CPU.

The Inno Setup script also runs a `VerifyCudaInstall` hook after the CUDA download task completes. The hook checks for the `.cuda_installed` marker (which `install_cuda.ps1` only writes after every expected DLL is present and SHA-verified) and surfaces a `MsgBox` pointing at `{app}\cuda\install.log` and the tray recovery action when the marker is missing. This is what makes a hidden install failure visible to the user instead of letting the installer report success on a half-installed CUDA tree.

### DictationHistoryWindow Behaviour

- **Backing store**: File-backed via `DictationHistory` (`src/jarvis/dictation/history.py`); entries are newest-first with `id`, `text`, `timestamp`, `duration`. Disk is the source of truth — the window must not assume its in-memory instance is authoritative.
- **Hidden windows are inert**: Signals from the dictation engine must not mutate the widget tree while the window is hidden; pending entries are surfaced on next open instead. The engine persists entries regardless, so no data is lost.
- **On show, reload from disk and rebuild**: The window reads disk state on every show, because the daemon may be in a separate process (subprocess mode) or may have recorded entries while the window was hidden (bundled mode). In-memory state alone is not trusted.
- **While visible, poll for external writes**: A short interval timer watches the history file's mtime and reloads on change so subprocess-mode dictations appear without requiring a re-open.
- **Rebuilds replace the container**: `_reload()` builds a fresh list container and installs it into the scroll area via `takeWidget()` + `setWidget()`; the previous container is hidden and `deleteLater()`'d. This atomic swap sidesteps every class of orphan-during-paint issue that surgical layout edits invite.
- **Reload deferred off showEvent**: `showEvent` schedules the rebuild via `QTimer.singleShot(0, ...)` rather than mutating the widget tree inline, so the first paint pass sees a stable tree.
- **No emoji codepoints in `strftime` format strings**: On Windows with the bundled Python 3.11, `datetime.strftime` routes through the C locale encoder and raises `UnicodeEncodeError` on non-BMP codepoints (e.g. 📅). When that exception escapes a Qt slot invocation, Qt6Core triggers a fast-fail (0xc0000409) and the whole app dies. Build timestamp labels by interpolating emoji outside `strftime`.

### LogViewerWindow Features

- Real-time log streaming from daemon
- Monospace font for readability (JetBrains Mono on macOS, Consolas elsewhere)
- **Report Issue button**: Opens GitHub issue with:
  - Pre-filled bug report template
  - Auto-redacted log contents (emails, tokens, JWTs, passwords, etc.)
  - Logs in collapsible `<details>` section
  - Version and platform info
  - Log truncation preserves the init section (everything up to the last `─`×50 separator) + recent tail (most useful for debugging); middle lines are truncated
  - Targets `GITHUB_REPO`, the repository the updater reads releases from; `_new_issue_url` builds the URL for this button and for the crash dialog, so a report and an update check always address the same project

### Splash Screen

Animated loading screen shown during startup with:

- Pulsing orb animation (matches theme colors)
- Status text updates ("Checking Ollama...", "Starting daemon...")
- Frameless, centered, always-on-top

## Daemon Integration

The desktop app runs the Jarvis daemon in a **QThread** (bundled mode) or **subprocess** (development mode).

```
┌─────────────────────────────────────────┐
│           Desktop App (Main Thread)      │
│  ┌─────────────────────────────────┐    │
│  │         Qt Event Loop            │    │
│  │  - Tray icon interactions        │    │
│  │  - Window management             │    │
│  │  - Signal/slot communication     │    │
│  └─────────────────────────────────┘    │
│                   │                      │
│                   │ signals              │
│                   ▼                      │
│  ┌─────────────────────────────────┐    │
│  │      DaemonThread (QThread)      │    │
│  │  - Runs jarvis.daemon.main()     │    │
│  │  - Captures stdout/stderr        │    │
│  │  - Emits logs to LogViewer       │    │
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘
```

### Daemon Callbacks

The desktop app registers callbacks with the daemon for:

- **Diary updates**: Shows DiaryUpdateDialog when session ends
- **Clean shutdown**: Ensures graceful exit with diary save, even once the console is gone (see Shutdown and the Console)
- **Stop for new code**: in subprocess mode only, the desktop app writes `STOP_WHEN_IDLE` to daemon stdin and the daemon answers on its console with `STOPPING_FOR_NEW_CODE` (see Restarting for New Code).
- **Fast shutdown**: Calls `request_stop(skip_diary_update=True)` in bundled mode, or sends `SHUTDOWN_SKIP_DIARY` over daemon stdin in subprocess mode. This skips only the final forced diary update; dictation, voice, TTS, MCP runtime, and database cleanup still run.

#### Bundled Mode (QThread)

In bundled mode, the daemon runs in the same process, so callbacks can be set directly via `set_diary_update_callbacks()`. The DiaryUpdateDialog receives:
- `on_chunks`: List of conversation chunks being summarized, as they were said: the note that follows a lost reply is for the models (`reply.spec.md`, A Reply Lost After a Tool Ran)
- `on_token`: Streaming tokens as the diary is generated
- `on_status`: Status messages ("Writing diary entry...")
- `on_complete`: Completion signal (success/failure)

Chat has no stdout bus in this mode: the chat window and the dashboard each call `jarvis.daemon.submit_text_query` directly (see Dashboard for the dashboard's route). Cancellation and rewind are direct calls too.

#### Subprocess Mode (Development)

In subprocess mode, the daemon runs as a separate process. IPC is achieved via stdout:
- **The launch's secret**: for each launch the desktop app names a secret of its own (`secrets.token_hex(16)`) in the daemon's environment, under the name `CONSOLE_TOKEN_ENV` in `jarvis.utils.console` (`JARVIS_CONSOLE_TOKEN`), which the desktop app reads without loading the daemon. The daemon takes it out of its environment as `jarvis.daemon` is imported, before it starts anything, so no process she starts inherits it (a Claude Code job, an MCP server, the face's renderer); a process running as the user can still read the environment she was started with where the system keeps it, as Linux and macOS do. She starts each of her control lines with it: her diary and chat events and her stop for new code. Anything she runs can have her print on that console, a tool's error or a page it read among them, so the desktop app follows a line only when it starts with this launch's secret. Any other line is console text: never followed, whatever it looks like, and shown in the log viewer unless it is a chat line, since chat lines never reach it, with the secret or without; one shaped like a control line is noted in the debug log, without its content. The secret is never shown: it is taken out of every line, wherever it appears, before anything reads or shows the line (her print can share a line with another thread's text, or with another print of hers). A daemon started without one (from a terminal) prints her control lines without it, and nothing reads them. One whose code does not read the secret, started by hand once the checkout holds such code, prints them without it too: the desktop app follows none of them (her replies reach no window, her stop for new code restarts nothing) until the app is relaunched on that code. A restart for new code never goes there (see Restarting for New Code).
- **Diary updates**: Daemon emits JSON events prefixed with `__DIARY__:` (e.g., `__DIARY__:{"type":"token","data":"Hello"}`)
- **Chat events**: Daemon emits `__CHAT__:` events (start/token/stage/complete/busy, the confirmation events, the rewind verdicts, `delegation_done` for a Claude Code report); the desktop app writes queries, cancellations, rewinds and confirmation decisions to the daemon's stdin as `__CHAT_QUERY__:`, `__CHAT_CANCEL__`, `__CHAT_REWIND__:` and `__CHAT_DECISION__:` lines (see `chat_window.spec.md`). Her chat lines never reach the log viewer, in either mode.
- Desktop app intercepts these lines from her console, read after her launch's secret. Her diary events still reach the log viewer, and a stop hands them alone to the DiaryUpdateDialog while it waits
- DiaryUpdateDialog's `process_log_line()` parses and emits signals
- Chat IPC lines are marshalled onto the Qt main thread via `ChatIpcSignals`, then `_on_chat_ipc_line()` forwards them to `ChatWindow.process_ipc_line()` and, when it is open, to `DashboardWindow.process_ipc_line()`
- When the daemon starts, stops, or a subprocess exits unexpectedly, the tray updates any open ChatWindow lifecycle banner and clears or refreshes its stdin hooks (submit, cancel, control), the dashboard's submit hook and the confirmation decision writer together, so no window writes to a dead pipe.
- Same UI experience as bundled mode

### Stopping

`stop_daemon` waits for the daemon's final diary pass: up to `DAEMON_SHUTDOWN_WAIT_SECONDS` (60 s, longer than the diary pass's own 45 s) for a subprocess, which is then killed, and up to three times that for a thread, after which the tray stops waiting and marks her down even if the thread is still running (a thread cannot be killed). The wait keeps the Qt event loop turning (all but the bundled fast stop, which blocks), so the windows stay alive and so does every way of starting or stopping the daemon: the tray's toggle and fast stop, the setup wizard, the restart Settings offers (from the tray and from the dashboard's gear), the status timer, the daemon thread's `finished` signal and the exit cleanup a termination signal runs. A modal window opened from inside the wait (Settings, Runtime Status, Check for Updates) runs its own event loop, so the stop, its timeout included, resumes only once that window closes.

One stop runs at a time. `_daemon_stopping` is set for the whole of `stop_daemon`, released when it returns whether it succeeded or failed, and while it is set:

- `stop_daemon` and `start_daemon` return without doing anything. A daemon started inside a stop would be killed by that stop's timeout (subprocess), or forgotten while it runs, microphone live, under a tray that reads Stopped (bundled).
- The tray says so: the toggle reads `⏳ Stopping…` and the status line `🟠 Status: Stopping…`. The toggle, `⚡ Stop Now (Skip Diary)` and `🔧 Setup Wizard` are disabled. A chat window, open already, brought forward or first created during the stop, shows that she is stopping and takes no message: she is still listening until the daemon exits, but she is going.
- Settings can still be edited and saved, but saving offers no restart: a tray notification says she is stopping and that the settings apply the next time she starts. It is a notification rather than a dialog so that it does not hold the stop.
- `show_setup_wizard` does nothing.
- The status timer and the thread's `finished` signal leave a daemon that ends to the stop, which alone reports how it ended: `stopped`, never `crashed`.
- The exit cleanup (`cleanup_on_exit`, run directly by the SIGINT/SIGTERM handler) asks a subprocess daemon to exit by closing its stdin, as the stop does, and waits for her diary rather than terminating her.

A stop that completes marks the daemon down, tells the windows `stopped` and publishes `ASLEEP` in both modes. A stop that fails leaves the daemon marked running and the toggle offering to stop her again.

### Restarting for New Code

Run from a source checkout, the daemon is the checkout's code as it was when she started, and so is the configuration she read. When a commit lands, a fix merged and pulled or a branch checked out, she would go on with the old code until someone restarted her, and the fix would look like it did nothing. So the tray restarts her on the new code, at a moment when nothing is lost:

- **What counts as new code.** The commit the checkout holds, read with `git rev-parse HEAD` in the repository the daemon is started from, the directory above `src` (`_checkout_revision`): once as the daemon starts, then every `NEW_CODE_CHECK_SECONDS` (30 s) while she runs. A commit, a pull, a merge or a branch switch moves it; edits not committed do not. Where that directory holds no `.git`, or without `git` on the PATH, or when git does not answer within 5 s, no commit is read and nothing is checked; reading it never keeps her from starting. Git runs without a console window. A bundled build never checks: its code changes with an update (see "Update System"). The setting `restart_on_new_code` (default on; Settings, Features, "Restart on New Code") switches it off; a settings load that fails counts as off. Switching it off does not withdraw a request already sent.
- **New code that a restart cannot run.** While git is in the middle of a rebase, a merge, a cherry-pick, a revert or a bisect (what `git rev-parse --git-path` names for them exists), the working tree may hold conflicts or a commit that is not the end, so nothing is asked and the next check looks again; a state git cannot tell counts as under way. When the commits change `requirements.txt`, which only the launch script installs, nothing is asked either: the log viewer says `🔄 New code needs new dependencies: relaunch the app to run it` and a tray notification titled "New Code Needs a Relaunch" says so, once per daemon, and she keeps the code she has. When the code at the new commit does not read the launch's secret (nothing under `src/jarvis` names `JARVIS_CONSOLE_TOKEN`, see Subprocess Mode), nothing is asked either: the tray would follow none of her lines, so her replies would reach no window and her stop for new code no restart. The log viewer says `🔄 New code does not read this app's console secret: relaunch the app to run it` and the same notification says so, once per daemon, and she keeps the code she has. A search git cannot do counts as reading it.
- **The tray asks, the daemon chooses the moment.** On a new commit the tray writes `STOP_WHEN_IDLE` to the daemon's stdin, once per daemon, and the log viewer says `🔄 New code in the checkout: Jarvis restarts once she is idle`. Until then the daemon looks at nothing. It stops itself, the usual way and with its diary, once nothing has been in hand for `IDLE_STOP_QUIET_SECONDS` (60 s): her published state is `IDLE` (no question being collected, no hot window, nothing being thought or said, no dictation), no query holds the query lock (a typed one included), no satellite is connected, no Claude Code job runs, no routine is in flight, no question of hers waits for his answer (one whose time ran out does not count), and no words have been heard in that time, whoever said them and whether or not they were for her (`VoiceListener.last_words_heard_at`). Anything else resets the count, so she does not go while he talks in the room, nor during a live. Words being heard or read (an utterance open, or closed and not yet handled: `VoiceListener.hearing_now`) put the stop off without resetting the count, since her published state does not change while they are and their time is known only once they are handled; noise that opens an utterance only postpones her. A check that cannot be read counts as something in hand. The console then says `🔄 Nothing in hand: stopping to restart on the new code` (`STOPPING_FOR_NEW_CODE`).
- **The tray starts her again.** A daemon the tray asked, and whose console said that line (after her launch's secret, see Subprocess Mode, and after the tray asked: a line without the secret, such as a reply of hers quoting it or a tool's error printing it, is not her announcement, and neither is one she printed before the request), is started again once its process has ended, whatever its exit code (a process can fail in its teardown after saying it), as the toggle would start her, with no "ended unexpectedly" notification; the log viewer says `🔄 Starting Jarvis again on the new code`, and a tray notification titled "Jarvis Restarted" says she runs the new code. One that ends without saying it, or that the tray never asked, is reported as it always is, and not started. A start that fails is reported by the start itself, and the tray then shows her stopped. One that said it and still runs `NEW_CODE_STOP_WAIT_SECONDS` (180 s, three times `DAEMON_SHUTDOWN_WAIT_SECONDS`: no one waits on this stop, and a healthy one can outrun a stop's 60 s by her diary's embedding) after the tray read the line is killed, at the first status check past that time, skipping what is left of her shutdown: a teardown that hangs would otherwise leave her deaf with no word of it, at a moment chosen because no one was there. The log viewer says `⚠️ Jarvis did not end within 180 s of stopping for the new code: ending her`, and once her process has ended she is started again as if she had ended herself. The kill is tried once per daemon. When her process has not ended a second after it, the log viewer says `⚠️ Jarvis could not be ended: she is not listening` and a tray notification titled "Jarvis Is Not Responding" says so; she is started again whenever her process does end. One that was asked and has not said it is never killed: she waits for her moment as long as it takes. A stop in progress is the stop's own, and the status check leaves it alone. Each daemon's console is read by a reader of its own, handed its process and its secret; when the line has not been seen as her process ends, the tray waits up to 2 s for that reader to finish what was left (the line comes before her diary pass, long before her end). A stop the user asks for while she waits for her moment is a stop: she is not started again. The new daemon reads the commit afresh, so several commits that land while she waits cost one restart.
- **What a restart does not reload.** The tray's own process, the dashboard and the windows with it, runs the code it was launched with. When the commits since the app was launched change anything under `src/desktop_app`, the notification says so, and that those changes apply once the app is relaunched; every later restart says it again until it is.

`tests/test_tray_new_code.py` drives the tray against a real git repository standing in for the checkout; `tests/test_daemon_stop_when_idle.py` covers the daemon's side, what holds her, what starts the count again and what only puts it off.

### Shutdown and the Console

The daemon's shutdown (`_shut_down` in `jarvis/daemon.py`) is a sequence of steps, in this order: dictation, the reminder scheduler, the routine dispatcher, the routine in flight, the Claude Code job, the satellites, the voice listener, the chat worker, the final diary pass (left out by a fast stop), speech, the face, the MCP sessions, the database, and the profile cache's listener on core writes. Each step is written to the debug log before it runs (`shutdown: <step>`). A step that raises is logged, reported on the console (`⚠️ Shutdown: <step> failed`) and costs that step only: the next one still runs, and the shutdown always ends with `👋 Daemon stopped`. A second Ctrl+C, which the daemon's signal handlers raise as `KeyboardInterrupt`, is the same: it cuts short the step it lands in (`⚠️ Shutdown: <step> interrupted`) and the steps after it still run.

The console can be gone before the shutdown is over. In subprocess mode it is the pipe the desktop app reads, and the pipe closes when the app's process ends, whether or not the app waited for the daemon. The daemon's entry point (`python -m jarvis.main`) wraps stdout and stderr so that writing to the console never raises. A console that is gone (the pipe or the file beneath it reports an error, or there is no console at all) is given up for the rest of the run, and the shutdown goes on unchanged, diary included. A console that is still there and refuses one line is kept: a line it cannot encode goes out with what it cannot carry replaced, and any other refusal costs that one write, so the chat and diary events that follow still reach the desktop app.

**The log file.** When `JARVIS_DEBUG_FILE` names a file, that entry point mirrors everything the daemon prints into it, each line once and whole, written before the console so that it is there whatever the console does, and with the launch's secret left out (see Subprocess Mode); the moment a console went is noted in the file (`🔌 <stdout> gone (…)`), after the line in progress. Lines from several threads never splice: each thread's text reaches the file a whole line at a time, under one lock both streams share. The daemon's debug lines reach the file through that mirror. A process whose console is not mirrored (the desktop app itself, and the daemon run in its thread in bundled mode) appends its debug lines to the file itself. The talking face's renderer is started without `JARVIS_DEBUG_FILE`: what it prints reaches the file once, through the daemon, which relays it as plain text with colour codes dropped (`jarvis/output/face/face.spec.md`). A run of `tests/` or of `evals/` blanks `JARVIS_DEBUG_FILE` and `JARVIS_VOICE_DEBUG` for itself and for every program it starts, so one beside an app the developer has open writes nothing to that app's file (`tests/test_the_suite_keeps_off_the_running_assistant.py`).

## Theme System

All UI components use a consistent dark theme defined in `themes.py`:

```python
COLORS = {
    "bg_primary": "#09090b",      # Deep space black
    "bg_secondary": "#18181b",    # Slightly lighter
    "accent_primary": "#f59e0b",  # Amber
    "accent_secondary": "#fbbf24", # Lighter amber
    "text_primary": "#fafafa",    # White
    "text_secondary": "#a1a1aa",  # Muted
    ...
}
```

Components use `JARVIS_THEME_STYLESHEET` for consistent styling across all dialogs and windows.

## Update System

The desktop app includes an auto-update mechanism:

1. **Check**: Queries the GitHub releases API of `GITHUB_REPO` (`updater.py`) for newer versions
2. **Notify**: Shows dialog with changelog and download option
3. **Download**: Downloads new installer with progress bar and verifies it against the release's checksum file (see "Integrity of what is installed")
4. **Install**: Platform-specific installation (see below)

Updates are only available in bundled mode (PyInstaller builds).

### Automatic check and its opt-out

Five seconds after launch the tray runs one check by itself. The `update_check_enabled` setting (default `true`; Settings, Features, "Check for Updates at Startup") switches it off: the check then returns without sending a request, so the app sends no update check on its own. The setting governs the update check and nothing else: weather, speech-model and voice downloads are other features with their own triggers. A check the user asks for with the tray's "Check for Updates" action is theirs and always goes out, whatever the setting says. An unreadable setting counts as off.

The check lists the releases of `Hocsman/jarvis` on `api.github.com` and sends no identifier of the user or of the install. Downloads come from the asset URLs that listing returns.

### Integrity of what is installed

Every release publishes a `SHA256SUMS.txt` next to its installers, in the format `sha256sum` writes (`<64 hex digits>  <file name>`, binary-mode `*` marker accepted). `scripts/release_checksums.sh` writes it from the built archives and both release jobs attach it. The updater runs nothing it has not verified against it:

- **Before the download**: the checksum file of the same release is fetched (10 s timeout, at most 64 KiB) and the line for the installer's asset name is read. The installer is hashed as it streams to disk, and `completed` is emitted only when its SHA-256 equals that line.
- **Before the install**: `install_update` hashes the archive again, immediately before extracting it, because it sat on disk while the session was saved. It takes the verified digest as an argument, so no caller can install without one.
- **Fail closed**: each of these refuses the update, tells the user in the progress dialog, writes the reason to the debug log and deletes the download: the release publishes no checksum file (nothing is downloaded); the file cannot be fetched, is not text, exceeds the size cap, lists the installer nowhere, or lists it with two different digests; the digest differs; the archive changed between download and install. The user can still update by hand from the release page.
- **What a refusal leaves running**: the session is saved, and the voice session stopped, only once the download has verified. Every refusal up to that point leaves the running session untouched. An archive that changes after that (the last case above) is caught by the second hash, which runs after the session has been saved and the voice session stopped; nothing is installed, and the user restarts listening.
- A client that downloads while the assets of the rolling `latest` release are being replaced sees a mismatch and refuses; retrying once the upload has finished succeeds. If a newer push cancels the swap midway, `latest` stays inconsistent (a client refuses it) until the next green push rewrites it.

What this proves and what it does not. The checksum file comes from the same release, over the same TLS connection to the same account, as the installer. It proves **integrity**: the bytes that run are the bytes the release lists, so a truncated or corrupted download, a proxy or cache altering one file, and an asset replaced without its checksum line are all caught. It does not prove **authenticity**: whoever can change a release (a compromised account, token or workflow) can change the installer and its checksum together, and the digest then matches. The trust root stays TLS to GitHub plus control of the `Hocsman/jarvis` releases. Authenticity needs a signature made with a key held outside GitHub (Authenticode on the Windows installer, Apple Developer ID notarisation, or a detached signature checked against a key pinned in the app). Builds are unsigned, and signing needs certificates or key custody this project does not have. The install remains the user's decision (the Update dialog) and the Windows installer asks for elevation.

### Release assets

A release is complete when it carries the installer of every platform (`Jarvis-Windows-x64.zip`, `Jarvis-macOS-arm64.zip`, `Jarvis-macOS-x64.zip`, `Jarvis-Linux-x64.tar.gz`) and `SHA256SUMS.txt`. The release workflow publishes a versioned release only after every platform has built, passed the bundle check and uploaded, and the rolling `latest` release is rewritten on every push to `develop` whose suite passed and whose every platform built, and only then. The bundle check is `scripts/check_bundle_layout.py` run against the finished build: it reads the build, launches nothing, and fails when a file the app opens at runtime is missing. The updater ignores a release that lacks the installer for its platform and refuses one that lacks the checksum file.

### Platform-Specific Update Installation

| Platform | Strategy |
|----------|----------|
| **macOS** | Extracts the update zip with `ditto -x -k` (Python's `zipfile` drops the symlinks Qt/Qt WebEngine frameworks rely on, producing a bundle macOS refuses to launch with "Jarvis.app can't be opened"; the release workflow creates the zip with the matching `ditto -c -k --keepParent`). Falls back to `zipfile.extractall` only when `/usr/bin/ditto` is missing — i.e. unit tests on Linux CI; production macOS always ships ditto, so the fallback never runs in the field. Then creates a shell script that waits for the current process (by PID via `kill -0`) to exit, moves the old `.app` aside to `Jarvis.app.backup` (one-generation rollback), moves the new bundle in, strips `com.apple.quarantine` so Gatekeeper doesn't re-prompt on unsigned builds, re-registers the swapped bundle with `lsregister -f` (LaunchServices caches the old inode across the `mv` and a bare `open` silently no-ops otherwise), relaunches with `open -n`, and falls back to execing the bundle's inner binary via `nohup` if `open` fails. Script output is captured to `~/Library/Logs/Jarvis/updater.log` (size-capped) so detached failures leave a diagnostic trail. The executable name is read from the new bundle's `CFBundleExecutable`, not hardcoded. No Finder/AppleScript automation. Pattern mirrors Squirrel.Mac's `ShipIt` helper. |
| **Windows** | Creates a batch script that waits for the current process (by PID via `tasklist`) to exit, then runs the Inno Setup installer with `/SILENT` so the installer's own progress window provides visual feedback during install, then relaunches the upgraded exe. Rollback is handled by Inno Setup's own in-session rollback + retained uninstaller data. |
| **Linux** | Creates a shell script that waits for the current process (by PID via `kill -0`) to exit, moves the old directory to `Jarvis.backup` for rollback, moves the new directory in, and relaunches |

### Update Flow (Windows/Linux)

```mermaid
sequenceDiagram
    participant App as Current App
    participant Batch as Batch Script
    participant New as New App

    App->>App: Download update zip, hashing as it streams
    App->>App: Compare with the release's SHA256SUMS.txt (refuse and delete on mismatch)
    App->>App: Save diary (pre-install callback)
    App->>App: Hash the zip again, then extract to temp dir
    App->>App: Create batch script (with current PID)
    App->>App: Save asset ID to track update
    App->>Batch: Launch batch script
    App->>App: Exit quickly (diary already saved)
    Batch->>Batch: Wait for PID to exit (tasklist loop)
    Batch->>Batch: Delete old executable
    Batch->>Batch: Move new executable in place
    Batch->>New: Launch new app
    Batch->>Batch: Clean up temp directory
```

### Important Notes

- **Diary is saved before update installation**: The `pre_install_callback` mechanism ensures the diary is saved before the update process begins, so no data is lost
- **Develop channel commit tracking**: Develop channel builds track updates by comparing commit hashes (extracted from the build version and release commit metadata or body), falling back to GitHub asset ID when commit metadata is unavailable
- **Robust Windows update**: The batch script waits for the actual process to exit (by PID) rather than using a fixed timeout, ensuring the update doesn't fail due to slow shutdown
- **Visible Windows install progress**: The Inno Setup installer runs with `/SILENT` (not `/VERYSILENT`) so its own progress window is visible while the install runs — bridging the gap between the download dialog closing and the new app launching, which would otherwise look like a hang
- **Quarantine stripping (macOS)**: The shell script runs `xattr -dr com.apple.quarantine` on the newly-installed bundle. Builds are unsigned (ad-hoc signing breaks Qt WebEngine's symlinks — see `release.yml`), so without this step Gatekeeper may re-trigger the "unidentified developer" prompt on every update
- **One-generation rollback (macOS, Linux)**: The previous `.app` / directory is moved aside to `<name>.backup` rather than deleted outright, so a user can restore the prior version manually if the new one fails to launch. The backup from the previous update is cleared before creating a new one, so at most one backup exists on disk at a time. This is a simplified version of Squirrel's versioned-folder rollback — enough safety for a single-bundle install, without the architectural overhead

## Packaging

The desktop app ships as a PyInstaller build described by `jarvis_desktop.spec`: a onedir folder on Windows and Linux (`dist/Jarvis/Jarvis.exe` or `dist/Jarvis/Jarvis`, next to an `_internal` folder that holds the data files), and a `Jarvis.app` bundle on macOS. Windows wraps the folder in an Inno Setup installer (`installer/windows/jarvis_setup.iss`).

### Data files

PyInstaller follows imports and nothing else, so every file the app opens through `Path(__file__)` is listed in the spec's `datas`. A module inside a package resolves such a file against its package folder, so the file lands at the path it has under `src/`. Today that is the dashboard page (`desktop_app/dashboard/index.html`, opened by `dashboard_window.py`) and the tray icons (`desktop_app/desktop_assets/*.png`). Python modules are never listed as data, they reach the build through import analysis. The `.ico` icons are embedded in the executable at build time and are not data.

The entry script is the one module that does not resolve against its package folder: PyInstaller places it at the root of the data tree, so its `Path(__file__).parent` is that root (`_internal` in a onedir build) and not `desktop_app/`. `app.py` is the entry script, and its tray-icon lookup (`get_icon_path`) builds `desktop_assets/<icon>` from that parent. In a frozen build it therefore looks for the icons next to the root, while they ship under `desktop_app/desktop_assets`, and the tray shows its drawn fallback icon. A lookup that resolves against the package folder (`sys._MEIPASS/desktop_app` when frozen) finds them where they ship.

A third-party package can open a data file from its own folder too, which import analysis does not bring and, for the packages listed here, no PyInstaller hook collects. `PACKAGE_DATA` in `scripts/check_bundle_layout.py` names each such package and the folders of it the app reads; today that is faster-whisper's `assets`, which holds its voice detector's model (Silero, used while `whisper_vad` is on), and the spec collects it with `collect_data_files('faster_whisper', subdir='assets')`. Without those files every transcription that asks for the detector fails; the listener and dictation then transcribe without it and say so (`jarvis/listening/listening.spec.md`), but the build is meant to carry them, and the bundle check fails one that does not. The check reads the installed package to know its files, so it runs with the Python that built the bundle and reports a package it cannot find.

The rule is enforced from the tree, not from a list kept by hand. `tests/test_pyinstaller_spec.py` runs the spec once per platform with PyInstaller's names stubbed, expands `datas` the way PyInstaller does, and fails when a runtime data file under `src/` is not bundled or lands somewhere else than the mirror of its place in the tree. That is the placement package modules look for; the check does not cover what the entry script opens itself. A file whose kind is unknown fails it too, until its suffix is classified in `scripts/check_bundle_layout.py`: guessing is how a file goes missing. The same test fails when a file of `PACKAGE_DATA` is not bundled where its package looks for it; there `collect_data_files` is stood in for by one held to PyInstaller's own on the installed package.

### Licence texts

`LICENSE` and `THIRD_PARTY_NOTICES.txt` ship at the top of the bundle's data tree on every platform. The Windows installer also copies both next to `Jarvis.exe`, and shows `LICENSE` on a wizard page before installing; a silent run, which is how the updater invokes it (`/SILENT`), skips the page.

`THIRD_PARTY_NOTICES.txt` is generated, not written by hand. `scripts/generate_third_party_notices.py` reads, offline, the licence each package declares in the metadata installed in the build environment. It covers the requirements the build bundles and the dependencies those declare. A requirement is bundled when the source or the spec's `hiddenimports` import it, unless the spec's `excludes` list it or the installer downloads it on request (the CUDA libraries); this is derived from the repository, not listed in the script. Packages that declare a GPL, LGPL or AGPL licence are marked as such, in an opening section and in their own entry. The file records what the metadata declares and makes no statement about how those licences relate to each other or to the project's `LICENSE`. It also records the platform and Python version it was generated on (`Generated on: ...`), because a build on another platform can carry other package versions, and a package installed for one platform only (`mlx-whisper`, macOS arm64) reads as not installed in an inventory generated elsewhere. It is regenerated, in the environment the build uses, whenever `requirements.txt` changes: `tests/test_third_party_notices.py` fails when a bundled requirement has no entry or a copyleft licence is not marked.

### Checking a build

`scripts/test_bundled_app.bat` and `scripts/test_bundled_app.sh` build, run `scripts/check_bundle_layout.py` on the result, and only then launch the app. The check looks for the executable the platform's build produces and for every runtime data file, licence text and file of `PACKAGE_DATA` at the place the bundle's layout gives it (`_internal` on Windows and Linux, `Contents/Resources` or `Contents/Frameworks` on macOS), and names each one that is missing. It reads the `PACKAGE_DATA` packages as installed, so it runs with the Python that built the bundle, and names a package it cannot find there. The Windows batch file asks for plain ASCII output.

## Memory Viewer

A Flask-based web interface for browsing what the assistant holds:

- Runs on `127.0.0.1:5050`, the only address the server binds. The window probes, loads and guards the viewer by that address, never by `localhost`: QtWebEngine tries `localhost` on `::1` first, where the viewer never listens, so another program bound to `[::1]:5050` would be shown in its place
- **Bundled mode**: Flask runs in a daemon thread
- **Development mode**: Flask runs as subprocess
- Opens in embedded QWebEngineView or system browser (macOS fallback)
- **Local-only gate**: the server answers only the `localhost` / `127.0.0.1` Host names, refuses a write whose Origin is present and not its own, and requires a per-launch token on every mutating request — the server mints it, embeds it in a `<meta>` tag of the page it serves, and the page's script reads it from there and sends it back as `X-Jarvis-Token`; the four bulk sweeps additionally require `application/json`, a shape no HTML form produces. Reads carry no token, except the read that writes: viewing a node increments its access score (the graph spec asks for it on a UI view), so `GET /api/graph/node/<id>` requires the token like a write, and a drive-by subresource GET from a foreign site cannot move the score. The other reads have no side effects (the ledger's 90-day prune runs at daemon startup and on the reminder scheduler's tick, not in the Activity GET), their integer query parameters are clamped to their range with a default on garbage (a negative SQLite LIMIT means "no limit"), and the sweep progress renderers escape every server-provided string they interpolate: node names are extracted from diary content and must arrive as text, never as markup. Every response, refusals included, carries `X-Frame-Options: DENY`, `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `no-store` and the content security policy described below: the token-bearing page is never framed by a foreign site (a clickjacked genuine page would be same-origin and tokened) and never served from a cache (a stale page wields a dead token). A listener already holding the port must identify itself via `/api/health` before the window is pointed at it; the probe talks to loopback directly, with no proxy, no redirect following and a capped read. Every refusal is logged
- **No remote content**: the page the viewer serves references no remote URL — fonts come from system stacks (a `system-ui` sans stack, a `ui-monospace` monospace stack) and the only stylesheet is the inline one — so opening the window never contacts a third party. The embedded WebEngine view backs the promise from its side: the page the window installs (`_LocalOnlyPage`, which the window hands its port) refuses every navigation, in any frame and however it is reached (a link, a redirect, a typed address), to anything but the viewer's own server: `http` on `127.0.0.1` and the viewer's port. Another loopback name or address (`localhost`, `::1`, `127.0.0.2`), another port on 127.0.0.1 (Ollama's 11434, say) and another scheme (`https`, `ftp`, `file://localhost/...`) are refused alike. Two schemes pass without a host check. Every `about:` address passes in any frame, for Qt's internal states. A `data:` address passes in the main frame alone: it is the self-contained document `setHtml` loads, a main-frame navigation, which carries the error page shown when the server fails to start or the window fails to open it. Nothing the viewer shows frames a `data:` document, so a sub-frame one is refused. A link or a script in a page that moves the main frame to a `data:` document opens nothing either: Chromium refuses a navigation the page starts there before the guard is asked. The error page escapes its message, so an error that contains markup shows as text. A refusal is logged with the address's scheme, host and port alone (no credentials, path, query or fragment). A link or a script that opens a new window opens nothing: the view creates no window. `tests/test_memory_viewer_navigation.py` drives the real window and its page in a process of its own. Subresource requests do not pass through the navigation guard; the served page's freedom from remote references covers that side, and the content security policy refuses any remote load the page might one day attempt (no directive names an origin other than the viewer's own).
- **Structurally hard to inject into**: the page holds the launch token, so script running inside it could write the user's memory files. Escaping every server-provided string keeps markup out of the page; the content security policy is the layer that still keeps script out on the day an escape is missed. The page runs one script, served from its own `/viewer.js` route (a read, so it holds no secret: the token rides in the page's `<meta>` tag), and carries no inline script and no event-handler attribute. The policy admits scripts from the viewer's own origin only (`script-src 'self'`, with no `'unsafe-inline'` and no `'unsafe-eval'`), refuses every other kind of load that is not named (`default-src 'none'`, `connect-src 'self'`), and forbids rebasing the page or posting a form elsewhere (`base-uri 'none'`, `form-action 'none'`). Styles keep `'unsafe-inline'` because the page sets them in attributes. Markup that slips past an escape therefore cannot run script: an `onerror` attribute, a `javascript:` URL and an injected `<script>` are all refused by the browser. It is not inert, though. It can carry a registered `data-action` name, plus the `dataset` values and enclosing elements that handler reads, and because inline styles are allowed it can be made invisible and laid over the page, so a single click runs that handler with the launch token. What stands between a missed escape and a write is the escape itself, the `confirm()` prompt that guards the deletions, the routine stop, the refusal of a proposal and the closing of an objective, and the server's own validation of what it receives. Nine handlers write without a prompt: the Core tab's save, the node panel's save, the new-node modal's Create, the Rappels tab's cancel, the Appris tab's keep button, and the Start button of each of the four bulk sweeps. Two rules in the script keep the chance of a miss and its reach small:
  - No handler is ever a string in the markup. Every click on markup the script builds goes through one route: the control carries a `data-action` name, which one delegated listener looks up among the handlers the script registered with `registerAction` (the topic tags, the delete buttons of memories, the buttons of the Rappels, Routines, Appris and Objectifs tabs, the knowledge tree's nodes and arrows, the node details panel, the Core tab's file buttons, and every button of every modal take this route). A click on a modal's backdrop takes it too: the overlay is built by one helper that stamps `data-backdrop-dismiss` on it, and the same listener closes it when the click lands on the overlay itself, not on anything inside it, unless the modal's work is in flight (`data-busy`). Only the page's own static controls (the tabs, the search box and date inputs, the maintenance, Activity, Rappels form and graph toolbar buttons, the canvas) listen for themselves, each wired once: at boot, except the graph toolbar and the canvas, which are wired the first time the Knowledge tab opens. What a handler acts on, a node id or any other value, reaches it through the `dataset` of the element or of one that encloses it (a modal's parent node id sits on the overlay), never through a handler string.
  - A value the server supplied (an id, a path, a name, the user's own sentence) reaches an attribute through the DOM (`dataset`, `title`, `value`, a class toggle), never by being spliced into a template literal. Text positions go through the one quote-aware `escapeHtml`.

  `tests/test_memory_viewer_csp.py` pins the policy, the absence of inline script and handler attributes, that every `data-action` in the page or the script has a registered handler (and every registered handler is used), that the script's click listeners are the delegated one plus an explicit allowlist of the page's static controls (a per-element click listener on markup the script builds is a failing test), that every modal overlay is built by the one helper that stamps the backdrop attribute the delegated listener closes on, and that no value is spliced into an attribute.
- **No proxy lookup**: opening the window sends no query on the network to find a proxy. QtWebEngine takes its proxy from Qt alone (a profile has no proxy setting of its own), and Qt follows the system by default: Windows' default automatic detection would make Chromium send a DHCP query and a DNS lookup for `wpad` on the first HTTP load, the viewer's loopback one included. The Chromium flag `--no-proxy-server` does not stop it. So the tray, at start-up and before it builds any window, gives Qt no proxy and no system lookup (`_give_qt_no_proxy`: `QNetworkProxyFactory.setUseSystemConfiguration(False)` and a `NoProxy` application proxy). The setting is process-wide and reaches every web view, the dashboard's included. Both views show local pages only, which Chromium never sends through a proxy, so a user behind one loses nothing. Nothing else in the desktop process uses Qt networking: the updater, the setup wizard and the daemon use Python HTTP clients, which read their own proxy settings and are untouched. A Qt network feature, or a view that loads a remote page, would ignore the system's proxy and has to revisit this. `tests/test_web_views_no_proxy.py` loads both real views in a process of its own and reads Chromium's net log: the proxy configuration it was given is empty, no discovery runs, no resolver is asked for `wpad`, and a proxy script the environment names (Linux) is never fetched. The viewer's HTTP load is what reaches Chromium's proxy resolution; the dashboard's `file:` and `qrc:` loads never do, so its half shows only that the page still renders. The test also checks that Qt has no proxy by the time the tray builds its first window.

Eight tabs: **Diary** (conversation summaries), **Core**, **Activity**, **Rappels**, **Routines**, **Objectifs**, **Appris**, **Knowledge** (the graph).

The Core tab is the surface for the user's own memory files (see `src/jarvis/memory/core.spec.md`). Each file shows its entries as the assistant reads them, retired ones struck through with the date and reason still legible, and its path so it can be found outside the app. Editing swaps to the raw Markdown and saves it back byte for byte: the file belongs to the user, and an editor that reformats what they typed, or drops a line its parser did not recognise, is one they stop trusting with the thing it holds.

The Knowledge tab hides the `user` and `directives` branches once they are empty. The core took them over, so a tab whose contents reach replies must not invite corrections to a line nothing consults. They stay visible while they still hold text, which is the window before the daemon next starts and hands it over. Every surface of the tab applies the same rule: the tree (`/api/graph/tree`), the canvas (`/api/graph/nodes`), Root's detail panel (its children list and count, from `/api/graph/node/root`) and the node badge in the header (`total_nodes` from `/api/graph/stats`). A branch is judged on its own text and on the nodes under it down to the depth the view reads: the page reads ten levels (the routes' default; its fetches ask for no other), and the panel and the badge, which take no depth, judge at that one. An empty node under a hidden branch goes with it, the canvas draws no edge to a hidden node, and the badge counts every stored node except those of a hidden branch. The badge is refreshed after each edit, creation or deletion of a node, since an edit can hide or show a branch. Only the view from the root hides them, and only while they sit directly under it: a branch asked for by its own id, or moved under another node, is returned as it is.

## Error Handling

### Crash Detection

1. On startup, creates a `.crash_marker` file
2. On clean exit, removes the marker
3. On next startup, if marker exists → previous session crashed
4. Offers to submit crash report to the issue tracker of `GITHUB_REPO`

Each test of the desktop app has a home of its own, so a run beside an app the developer has open leaves that app's marker, crash logs and lock as they are (`tests/test_desktop_app.py`).

### Fallbacks

- **No Ollama**: Shows setup wizard or auto-starts
- **No WebEngine**: Opens memory viewer in system browser, and the floating orb replaces the dashboard
- **Model not supported**: Warning dialog with option to change
- **Update failed**: Error dialog with details

## Platform-Specific Behavior

| Feature | macOS | Windows | Linux |
|---------|-------|---------|-------|
| Tray icon | Native menu bar | System tray | System tray |
| Ollama start | `open -a Ollama` | `ollama serve` (hidden) | `ollama serve` |
| Crash logs | `~/Library/Logs/Jarvis` | `%LOCALAPPDATA%\Jarvis` | `~/.jarvis` |
| Memory viewer | System browser* | Embedded WebEngine | Embedded WebEngine |
| Dashboard | Floating orb instead* | Embedded WebEngine | Embedded WebEngine |

*macOS bundled apps cannot show a QtWebEngine view (sandbox issues): the memory viewer opens in the system browser and the floating orb replaces the dashboard.

### Qt on Windows

Windows holds Qt at the release the suite is green on, because later releases fail to load `Qt6Core.dll` (loader status `0xc0000139`); the other platforms take the newest. The pin moves on evidence: `scripts/check_qt_pin.py` imports `QtCore`, `QtWidgets`, `QtSvg` and `QtWebEngineWidgets` of a candidate install in a child process each (a loader failure can end the process that triggers it, and one module failing must not hide the others), prints the runtime Qt and PyQt versions, exits non-zero if any module fails, and names the loader failure with what to try next. The procedure (when to re-test, what to run, what to update) sits beside the pin in `requirements.txt`.

### ONNX Runtime

`faster-whisper` and `piper-tts` both need `onnxruntime` and accept a wide range of it, so `requirements.txt` holds it with an exact pin per platform: the CI runners, the frozen build and developer machines run one inference runtime. Intel macOS has no wheel after 1.23.2 and holds that release; every other platform holds the release on which Piper synthesis is verified. The two environment markers are complements, so exactly one line applies wherever the file is installed. `tests/test_requirements_pins.py` checks that, that the line is an exact pin, and that it sits inside the range `faster-whisper` and `piper-tts` declare. The pins move only after checking that Piper synthesises in a frozen Windows build, because onnxruntime shares the process with Qt there; the rule sits beside the pins in `requirements.txt`.

## File Locations

| File | macOS | Windows | Linux |
|------|-------|---------|-------|
| Config | `~/.config/jarvis/` | `%USERPROFILE%\.config\jarvis\` | `~/.config/jarvis/` |
| Database | `~/.local/share/jarvis/` | `%USERPROFILE%\.local\share\jarvis\` | `~/.local/share/jarvis/` |
| Crash logs | `~/Library/Logs/Jarvis/` | `%LOCALAPPDATA%\Jarvis\` | `~/.jarvis/` |
| Instance lock | `~/Library/Application Support/Jarvis/` | `%LOCALAPPDATA%\Jarvis\` | `~/.jarvis/` |
