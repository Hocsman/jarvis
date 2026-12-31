Data privacy comes first, always.

All user-facing command line output should make use of emojis. Especially an initial emoji to start off the lines that depict what the line is about. Output should make use of indentation spacing to establish a visual hierarchy and aim to make output as easy to sift through as possible. Exception: Windows .bat scripts cannot use emojis (cmd.exe doesn't render Unicode properly).

Any important point in our logical flows should have debug logs using the `debug_log` method from `src/jarvis/debug.py`. Avoid excessive logging to keep the logs easily readable and actionable.

Any code change must either adhere to our spec files perfectly or you should ask the user to confirm changes, which should also propagate to the specs themselves. Spec files follow the \*.spec.md format and live next to the code that implements them. Always search for related spec files before starting any work. When corrected about how something should work, check if there's a spec for it and whether it needs updating.

### Spec File Registry

| Spec file | Covers | Key principles |
|-----------|--------|----------------|
| `src/desktop_app/desktop_app.spec.md` | System tray app, startup flow, daemon integration, windows (the orb and the face included), theme, updates | Desktop is separate from core; jarvis has no knowledge of desktop_app; the orb listens to nothing; the face window reads frames only while it is on screen; one stop at a time, and nothing starts or stops her inside it; new code in a source checkout restarts her only once nothing is in hand |
| `src/desktop_app/settings_window.spec.md` | Auto-generated settings UI from config metadata | Metadata-driven; only non-default values written; preserves unknown keys |
| `src/desktop_app/setup_wizard.spec.md` | First-run wizard (Ollama, models, Whisper, location) | Minimal friction; only shown when user action required; doesn't configure everything |
| `src/desktop_app/chat_window.spec.md` | Text chat interface alongside voice; shared conversation, no TTS, bundled callbacks + subprocess IPC | One conversation for voice + text; text never speaks; redaction shared with voice path |
| `src/jarvis/dictation/dictation.spec.md` | Hold-to-dictate engine, hotkey, clipboard paste | Independent from assistant pipeline; shared Whisper model; pause flag on listener |
| `src/jarvis/listening/listening.spec.md` | Voice listener, wake word detection, audio pipeline, acoustic echo cancellation, the reply thread | What she plays is taken out of the microphone before the listener reads it, on the canceller's own thread, and the canceller fails open; the microphone is read while she thinks and speaks; one reply thread answers in order, once her voice has stopped, and is the only one that speaks; a stop silences the reply in hand and drops the ones waiting, and so does a question he surely asked over her voice taken out of the microphone, which is answered next; only words heard after her spoken question can answer it; while her reply is taken out of the microphone and the hot window is on, what he says over it needs no wake word when the judge is sure it is for her, and her name still calls her |
| `src/jarvis/state.spec.md` | The assistant's shared state: the `JarvisState` values, who publishes each, the file that carries it between processes, who reads it | The state is the core's and a front end imports it from `jarvis`; publishing needs no Qt and never raises; what ends takes down its own state and no other; readers poll, nobody subscribes |
| `src/jarvis/latency.spec.md` | The latency journal: one row per spoken exchange with the time each stage took, the marks the pipeline calls, the first sound, retention, the report script | Durations and enumerations only, never text, enforced by the table's shape; every mark is a no-op without a turn and never raises; the first sound is when audio starts, not when synthesis starts |
| `src/jarvis/output/streaming.spec.md` | Speaking each sentence as it closes, before the reply is finished: segmentation, the echo reference, the failure path | Echo detection keeps seeing the whole reply; one reply is one turn, so the hot window opens once; `stop` drops every queued chunk; a backend that does not stream falls back to speaking the whole reply |
| `src/jarvis/reply/reply.spec.md` | LLM reply generation, tool use, profiles | Tools return raw data; profiles handle formatting |
| `src/jarvis/reply/planner.spec.md` | Task-list planner: pre-loop query decomposition + direct-exec step resolver for small models | Fail-open; tracks the chat model (only the router rides the warm small model); advisory for large models, direct-exec for small |
| `src/jarvis/tools/policy.spec.md` | Risk vocabulary, verdicts, `yuba/outils.md`, the gate at the tool funnel, the action ledger | Unclassified is destructive; the file is generated once then belongs to the user; refusing is not failing; the ledger records what was done, never what was seen |
| `src/jarvis/objectifs/objectifs.spec.md` | Multi-step goals: the `objectifs.md` page, the four tools, the completion judge (LLM #18), the prompt line, the tab | Nothing is written by deduction: every line carries its source, the judge's vocabulary cannot say "finished", and its verdict has no writer. No schedule and no envelope in this slice — a goal is remembered, never run |
| `src/jarvis/appris/appris.spec.md` | Propositions issues du journal : la page `appris.md`, `reviewLearnings`, la récolte à la coche, le contexte LLM #19, le mot `confirmé`, l'axe `reads_his_life` | Une proposition n'est pas une croyance et n'atteint aucun prompt ; la coche n'a pas de valeur par défaut et le temps n'est pas un acteur ; aucun modèle sur le chemin d'écriture ; ce qui part est la ligne telle qu'il l'a réécrite ; un refus est aussi durable qu'un accord |
| `src/jarvis/routines/routines.spec.md` | What runs unattended at a fixed hour: recurrence rules, the envelope in `yuba/routines.md`, the spoken-schedule extractor, `setRoutine`/`cancelRoutine`, the routine's catalogue in the engine, the four re-checks at the gate | Every default leans shut; an empty list is empty, not "all"; a routine can only ever read, and only inside its envelope; the user's profile stays home unless the block asks for it; creating one is `action`, so it costs a human yes |
| `src/jarvis/reminders/reminders.spec.md` | The `rappels` table, the time extractor (LLM #16), `setReminder`, the scheduler thread, the Rappels tab | A reminder is a promise: late, clumsy or repeated beats silent. Wall clock, not monotonic — the opposite of the confirmation TTL. Delivery settles it, never queueing. She never claims one she has not read back from disk |
| `src/jarvis/projets/projets.spec.md` | Handing a project folder to Claude Code: finding the project from a spoken name, the `claudeCode` tool and its risk by arguments, running the agent headless, the report delivered when the job ends, `stopClaudeCode` stopping a running job, the ledger bracket, what the system prompt says she can do with the projects | The one feature whose point is sending the user's code to a cloud, so it is off until a folder is named; a change runs only on the project its card names exactly, a question is denied every tool that writes or executes; the task goes in on stdin, never on the command line; one job at a time; she says a job has started, never that it is done, and that it has stopped only once its process is gone |
| `src/jarvis/tools/selection.spec.md` | Tool selection: the four strategies (`all`, `keyword`, `embedding`, `llm`), the always-included tools, the router's model chain and its fallbacks, the URL cue | The router keeps the prompt small for small models; it fails to the keyword strategy, never to the full catalogue; `stop`, `remember` and `forget` are always offered, and a pasted URL always offers `fetchWebPage` |
| `src/jarvis/tools/builtin/screenshot.spec.md` | screenshot tool: the text on the screen, captured and recognised on the machine (Windows' own recogniser; a dragged rectangle and Tesseract on macOS), fenced as untrusted data | The pixels never leave the machine, the recognised text goes where the reply model is; asked about by default, a spoken yes is enough, and his `outils.md` line decides; never in a routine; a reading that cannot be done fails and says why |
| `src/jarvis/tools/builtin/agenda/read_agenda.spec.md` | readAgenda tool: the user's calendar read from an `.ics` file or a private iCal address (`agenda_source`), the days worked out by code from a small vocabulary, the events' times, titles and places fenced as untrusted data | Read-only by construction and off until a source is named; only time, title and place leave the calendar, never a description, an attendee or a link; asked about by default, a spoken yes is enough; never in a routine; the address is a secret kept out of replies and logs; a source that cannot be read fails and says why, and an event that cannot be placed is counted |
| `src/jarvis/tools/builtin/project_activity.spec.md` | projectActivity tool: what changed in the projects of `claude_code_projects_dir`, read from git (commits of the period on the local branches, files not committed), one call for every project, fenced as untrusted data | Read-only and leaves the repository as it was; off until the projects folder is named; only commit titles, file names and dates leave, never a message body, an author or a file's content; `lecture`, so a routine can reach it, unlike `readAgenda`; a repository's own config cannot make a reading run a program; a project that cannot be read is named, never dropped |
| `src/jarvis/tools/builtin/tool_search.spec.md` | toolSearchTool escape hatch for mid-loop tool routing; a search finds a tool by its exact name | Re-runs the same router, unless the query is only tool names; never removes stop/self; capped per reply |
| `src/jarvis/tools/external/mcp_runtime.spec.md` | Persistent MCP runtime: per-server long-lived stdio session, queue-based dispatch, retry on transient session loss | One worker per server keyed by config; calls to the same server serialise; `MCPServerSessionError` for session-level failures; opt-in `idle_timeout_sec` for stateless servers |
| `src/jarvis/reply/prompts/prompts.spec.md` | System/user prompt templates | — |
| `src/jarvis/tools/builtin/web_search.spec.md` | webSearch tool: cascade fetch, SSRF guard, prompt-injection fence, links-only envelope | Untrusted web content is fenced as data, not instructions; rank preference over speed; honest failure over confabulation |
| `src/jarvis/tools/builtin/time_tool.spec.md` | getTime tool: time and date lookup across cities and timezones | Deterministic; LLM-free; no network calls for bare IANA zones or local time |
| `src/jarvis/tools/builtin/weather.spec.md` | getWeather tool: which place (argument, detected, utterance, `weather_city`, ask), the name rule on the geocoded place, the search in the user's language, the home-city fallback, the place said with its region | Only the geocoder's first result is judged and it must carry the asked name, as whole words; never another place's weather in silence; a wrong place must be heard |
| `src/jarvis/utils/location.spec.md` | GeoIP location detection | Privacy-first; local GeoLite2 DB only |
| `src/jarvis/memory/core.spec.md` | The two files the user owns: `profil.md`, `regles.md`, their grammar, the source on every line, retiring by strikethrough | Written only when he asks or corrects, never by deduction; the file is his and hand edits win |
| `src/jarvis/memory/graph.spec.md` | Node graph memory (v2), self-organising tree, UI explorer | Dynamic structure; access-aware; auto-split on write is built, auto-merge and housekeeping are not |
| `src/jarvis/memory/provenance.spec.md` | Where a world fact came from: the `web`/`outil`/`inconnu` vocabulary, the tool-bearing window, the gate on extraction | Provenance is a property of the transcript, not a judgement about the prose; a window with no tool holds no lookup, so it yields nothing and the model is not asked; there is no word for "the model said it" because such a fact is not written; `inconnu` exists so the migration never lies |
| `src/jarvis/memory/summariser.spec.md` | Diary summariser prompt contract, hygiene rules (deflection, attribution, topic separation), and bulk-sweep clean button | The prompt is the only write-time defence, with no post-process scrub; corrupted summaries poison every downstream consumer |
| `src/jarvis/memory/recall_gate.spec.md` | Deterministic skip-enrichment heuristic when the hot window covers a follow-up | Fail-open; language-agnostic via `\w{3,}` + `re.UNICODE`; planner intent always wins |
| `src/jarvis/llm/llm.spec.md` | Pluggable LLM backend abstraction: `LLMBackend` ABC, `OllamaBackend`, `OpenAICompatibleBackend`, `AnthropicBackend`, factory dispatch on `llm_provider`, `get_embedding_backend` override, v2 config migration, function-style helpers | Provider-agnostic interface so Jarvis can run on Ollama, an OpenAI-compatible server (LM Studio / oMLX / llama.cpp / vLLM / LocalAI) or the Anthropic Messages API; `llm_provider` accepts those three values only; the Anthropic key goes to api.anthropic.com and nowhere else; every call site resolves its backend through the factory; backends fail soft; a model runs where it lives: a local tag behind a remote endpoint, and behind a local one a tag Ollama lists, run on local Ollama, a private context's pin whatever its shape; the provider's own chat model stays on the provider however it is spelled; the reminder and routine readings follow the chat model when it is remote (`chat_is_remote`), the pin aside |
| `src/jarvis/output/face/face.spec.md` | The talking face's renderer: the child process and its handle, the clock that stamps each frame with the moment its audio is heard, watching and resting, her lips at rest, cuts, the shared memory front ends read, Ditto vendored and run through TensorRT, the pinned weights and the per-GPU engines | The portrait, her audio and the frames never leave the machine; the renderer fails alone and the voice never waits on it, held back only by the face's fixed delay while someone watches; a frame is never shown before its moment; the GPU rests while no one watches |
| `src/jarvis/satellite/satellite.spec.md` | Voice devices of the local network (StackChan, xiaozhi firmware): the configuration and voice doors, the key, a turn from Opus to Opus, pacing, which of the device and the computer answers, the `robot` origin, what the device does for her: its volume (`setVolume`), its camera (`useCamera`), its head (`turnHead`) | Off opens no port; no key, no session; the local network only; one conversation shared with the microphone and the chat; the ears are the listener's Whisper; what is said during a conversation on a device is answered there and nowhere else; a voice through a satellite never authorises a destructive action; he is asked before each photo unless he has freed it, and no photo is kept; what she says of the device's volume and of its head is what the device says of itself |
| `src/jarvis/output/tts.spec.md` | The four speech engines (Piper, Kokoro, Chatterbox, Kyutai): engine selection, the queue and its callbacks, speaking state, interrupt semantics, what the echo detector relies on, Piper voice choice per reply (language map, pinned fallback), download and fallback | Synthesis is local; a completion callback means the words were heard; an interrupted reply is unheard and opens no window; a pinned voice is never substituted; the configured language outranks the language heard |

The LLM contexts graph at `docs/llm_contexts.md` maps every LLM call in the app (model, gating, inputs, outputs, limits, flow). Keep it up-to-date at all times: any change that adds, removes, or alters an LLM context (model resolution, timeout, cap, prompt source, gating flag, data-flow edge) must update `docs/llm_contexts.md` in the same PR.

Avoid hardcoded language patterns as this assistant needs to support an arbitrary amount of different languages.

Tools define when/how to be used and return raw data without LLM processing. The unified system prompt in `src/jarvis/system_prompt.py` handles response formatting and personality through the daemon's LLM loop.

## Git Workflow

The default branch is `develop`. All PRs and feature branches must target `develop`, not `main`.

Use [Conventional Commits](https://www.conventionalcommits.org/) for all commit messages and PR titles (e.g. `fix:`, `feat:`, `refactor:`, `docs:`, `test:`, `chore:`).

When pushing commits to a PR, always update the PR title and body to cover the entire changeset.

After creating a PR, run the `/review-pr` skill on it before considering the task complete.

Squash-merged commits on `develop` should only carry the PR number in the title (e.g. `(#171)`), never the originating issue number. Issue references belong in the commit body as `Closes #NNN` so that they auto-close when the commit reaches `main` on release.

## Issue Triage

Use the `/triage` skill for triaging open issues and discussions. It owns the full workflow, diagnosis patterns, labelling conventions, and reply tone.

## Releases

"Release" means fast-forwarding `main` to the current tip of `develop` and pushing it. No merge commit, no force push.

**Push to `fork`, never to `origin`.** In this checkout `origin` is the upstream project (`isair/jarvis`) and `fork` is ours (`Hocsman/jarvis`). The local `main` tracks `origin`, so it holds *upstream's* main and has diverged from our `develop` — `git checkout main && git merge --ff-only develop` fails there, and `git push origin main` would put our work on somebody else's project. Push the branch straight across instead, which is the same fast-forward without touching the local `main`:

```bash
git fetch fork && git push fork develop:main
```

Sync local `develop` with `fork/develop` first so you ship the real head. Releasing is what triggers the release workflow and the auto-close of issues referenced by `Closes #NNN` in the develop commits.

## Development Environment

The project uses a micromamba environment at `.mamba_env/`. Always activate it before running builds, tests, or the app:

```bash
eval "$(micromamba.exe shell hook --shell bash)" && micromamba activate "$(git rev-parse --show-toplevel)/.mamba_env"
```

### graphify (optional, per machine)

graphify maps the code into a knowledge graph that the `## graphify` rules below query. It is a tool installed on each machine, not a project dependency, and `graphify-out/` is ignored: a fresh clone or a worktree has no graph, and those rules apply only once `graphify-out/graph.json` exists.

- **Install**: the user installs it, at the version of the skill in `.claude/skills/graphify/.graphify_version`: `uv tool install graphifyy==0.9.82`. Never install or upgrade graphifyy yourself, and never into `.mamba_env`. If `graphify` is not on the PATH, say so and work without the graph.
- **Refresh**: `graphify update .` from the repository root. It parses the code locally and calls no model, but it rebuilds the whole graph (about 20 s), so refresh once before the next query after code has changed, not after every edit.
- **What leaves the machine**: `query`, `path`, `explain` and `update` stay local. `extract`, `cluster-only` and `label` read docs or name communities with a model: a provider key from the environment if one is set, otherwise the `claude` CLI. Run them only when the user asks, with `--code-only` and `--no-label`. Never feed graphify third-party content (`/graphify add`, `/graphify <url>`): the skill hands it to subagents that have a shell. Never run `graphify save-result`: the skill puts the answer inside double quotes, where the shell would run anything in backticks.
- **Disk**: each day the graph changes, graphify keeps a dated copy of it in `graphify-out/YYYY-MM-DD/` (about 25 MB, never pruned). Delete the old ones, or set `GRAPHIFY_NO_BACKUP=1`.
- **The `/graphify` skill** (Claude Code only) runs only when the user types `/graphify`. Its files are graphify's own: regenerate them rather than edit them, with `graphify install --project --platform windows` (the PowerShell variant kept here), then put `disable-model-invocation: true` back in the `SKILL.md` header and delete the `.bak` files left beside it. `LICENSE`, `LICENSE-MIT` and `NOTICE` are graphify's licence and stay. The same command rewrites the `## graphify` section below whole, so changes belong in this subsection, and it writes the hooks that point the agent at the graph into the ignored `.claude/settings.json`, on that machine only.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

## README Maintenance

Keep README.md up-to-date when making changes that affect user-facing functionality. Update the README when:
- Adding or removing built-in tools (update Features → Built-in Tools list)
- Changing configuration options (update Configuration section)
- Adding new MCP integration examples
- Changing system requirements or installation steps
- Fixing or introducing known limitations

README priorities (in order of importance):
1. **Privacy-first messaging** - The local/offline nature is a core selling point
2. **Quick install** - Users should get running in minutes
3. **Features list** - High-level capabilities at a glance
4. **Known limitations** - Be transparent about what doesn't work yet
5. **Configuration** - Only document options users actually need
6. **MCP integrations** - Examples for popular tools
7. **Troubleshooting** - Common issues with solutions

Keep sections concise. Use collapsible `<details>` for lengthy content. Avoid documenting internal implementation details - the README is for end users, not developers.

---

When the user says "remember" something, add it to AGENTS.md in the appropriate section (project-specific above the ---, or portable below).

Run your changes and test them manually, iterate until everything is good.

Always use TDD: write failing tests first, then implement the fix. Tests should verify **behaviours**, not implementation details. Test what the system does (observable outcomes), not how it does it (internal state, mock call counts, etc.).

Ensure all your changes are covered by all appropriate form of automated tests - unit, integration, visual regression, evals, etc.

Tests should verify mechanisms, not current values. Assert against config-driven or computed references rather than hardcoding specifics that change between migrations.

Run evals after finalising a change that can affect agent accuracy.

Any change to LLM prompts (system prompts, tool incentives, constraints, etc.) must be verified against a relevant eval case. If no eval exists for the behaviour being changed, write one first. The eval should demonstrate the improvement — i.e. it should fail or show worse results before the prompt change and pass or improve after.

### Comparing prompt variants: interleave the arms, never run them in sequence

A remote provider's behaviour drifts within a single session, so two arms measured one after the other are not comparable. Measured on this repo: a merge-prompt rule scored 6/8, then 7/8, then 15/15 across three sequential rounds, and on the strength of the last one it would have been declared healthy and nothing shipped. Interleaved call-by-call against its replacement, sharing the same window, the same prompt scored 7/25 against 25/25.

So a variant comparison alternates arms inside one loop, one call each per iteration. Anything else measures the hour rather than the prompt. The same trap sits under a plain before/after: change the prompt, re-run, and you have compared two different hours.

Sample sizes: three runs settle nothing. A one-line clause that measured 1/3 both before and after turned out to be a real 54% against 15% (p = 0.0078) once it had 26 runs an arm. Below about twenty an arm, expect to learn nothing and say so rather than reporting a number.

Commit your changes when you finish a fix or feature before moving on to the next task.

Before running `git commit --amend`, always check `git log --oneline -3` first to verify you're amending the correct commit.

Always use British English everywhere (e.g. "colour" not "color", "behaviour" not "behavior", "initialise" not "initialize").

Do not use em dashes (—) in GitHub issue/PR/discussion replies or any user-facing writing. Prefer a comma, a full stop, a colon, or parentheses depending on the clause. This applies to replies you post on the user's behalf and to text generated for them.

## Code, comments, specs, docs: describe the current state, not the history

The codebase is ours and releases are versioned. Git carries the history; the code carries the present. Anything you write that lives in a file (code comments, docstrings, `*.spec.md`, `docs/*`, READMEs) should describe what the system *is*, not what it *was* or how it *changed*. Avoid:

- "previously did X", "used to be Y", "this fixes the regression where…"
- "refactored to", "migrated from", "now uses", "no longer reads"
- "PR 2.5b will…", "deferred to follow-up", "TODO(PR X): drop this once…"
- Phases tables, migration rollouts, "Done / Pending" status columns inside specs

Commit messages and PR descriptions are the right place for "what changed and why" — they exist to be read in sequence. Files under `src/`, `docs/`, and `*.spec.md` are read as the present-day reference; historical narrative there ages badly and confuses future readers.

## Refactor completely or not at all

If you're touching every legacy call site, finish the job. Don't leave compat shims, fallback parameters, `SimpleNamespace` defaults, or `TODO(PR X)` markers for paths you are also rewriting in the same change. The whole point of doing the refactor is that the legacy shape goes away — keeping a half-converted state means future readers have to figure out which version of the contract is canonical, and the reasoning behind the old shape sits in the codebase as dead weight.

The exception is genuinely external boundaries the codebase does not own: on-disk config files written by a previous release, third-party API shapes, persisted database rows. Those need migration paths because users depend on them. Internal function signatures, helper modules, and call patterns inside `src/` are ours to change cleanly.

## Prompt-engineering: denial-template mirroring

When a small model keeps producing a canonical denial ("I only have access to the information you have shared in our current conversation", "I don't have any personal information about you", etc.), don't argue against the denial in the system prompt — that rarely wins against strong priors. Instead, phrase the injected context so it literally occupies the semantic slot the denial refers to. If the model denies having "information the user has shared in prior conversations", label the block exactly that. The denial stops triggering because the thing it claims to lack is now visibly present in the prompt. Arguing with the model's priors is expensive; feeding the denial its own words with the data pre-filled is cheap.
