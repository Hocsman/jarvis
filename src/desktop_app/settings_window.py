"""
⚙️ Jarvis Settings Window

Auto-generated settings UI driven by config metadata.
Reads/writes config.json directly and groups settings by category.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QScrollArea, QFormLayout, QPushButton,
    QMessageBox, QSizePolicy, QListWidget, QListWidgetItem,
    QStackedWidget, QInputDialog, QFrame,
)
from PyQt6.QtCore import Qt, QSize

from jarvis.config import (
    get_default_config,
    default_config_path, _save_json, _load_json,
    SUPPORTED_CHAT_MODELS, SUPPORTED_WHISPER_MODELS, WHISPER_LANGUAGES,
)
from jarvis.debug import debug_log
from desktop_app.themes import apply_theme
from desktop_app.mcp_catalogue import CATALOGUE, CATALOGUE_BY_NAME, MCPEntry


# ---------------------------------------------------------------------------
# Config field metadata
# ---------------------------------------------------------------------------

@dataclass
class FieldMeta:
    """Metadata for a single config field."""
    key: str
    label: str
    description: str
    category: str
    field_type: str  # "bool", "int", "float", "str", "choice", "device", "list", "map"
    choices: Optional[List[tuple[str, str]]] = None  # [(value, display), ...]
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    suffix: Optional[str] = None
    nullable: bool = False  # Whether None/"" is a valid value (shows "Default" option)
    example: Optional[str] = None  # "list" and "map" fields: a sample row shown when adding one


# Categories and their display order
CATEGORIES = [
    ("llm", "🤖 LLM & AI Models"),
    ("llm_provider", "🔌 LLM Provider"),
    ("tts", "🔊 Text-to-Speech"),
    ("piper", "🎵 Piper TTS"),
    ("kokoro", "🌸 Kokoro TTS"),
    ("kyutai", "🎙️ Kyutai TTS"),
    ("face", "👤 Visage"),
    ("chatterbox", "🎭 Chatterbox TTS"),
    ("voice_input", "🎤 Voice Input"),
    ("wake", "👂 Wake Word"),
    ("whisper", "🗣️ Speech Recognition"),
    ("vad", "📊 Voice Activity Detection"),
    ("timing", "⏱️ Timing & Windows"),
    ("memory", "🧠 Memory & Dialogue"),
    ("location", "📍 Location"),
    ("features", "✨ Features"),
    ("confirmation", "🙋 Permissions"),
    ("reminders", "⏰ Rappels"),
    ("routines", "🌅 Routines"),
    ("projets", "🛠️ Projets"),
    ("satellites", "📡 Satellites"),
    ("mcps", "🔌 MCP Servers"),
    ("advanced", "🔧 Advanced"),
]


_MAP_ARROW = "->"


def _map_to_rows(value: Any) -> List[str]:
    """The rows a ``map`` field shows: one ``key -> value`` per entry."""
    if not isinstance(value, dict):
        return []
    return [f"{key} {_MAP_ARROW} {val}" for key, val in value.items()]


def _parse_map_row(row: str) -> Optional[tuple[str, str]]:
    """One ``key -> value`` row as a pair, or None when it names no key or
    no value. Only the first arrow separates, so a value may contain one."""
    key, arrow, val = row.partition(_MAP_ARROW)
    key, val = key.strip(), val.strip()
    if not arrow or not key or not val:
        return None
    return key, val


def _rows_to_map(rows: List[str]) -> Dict[str, str]:
    """The dict a ``map`` field stores. A malformed row is dropped, and a
    key listed twice keeps its last value."""
    pairs = (_parse_map_row(row) for row in rows)
    return {key: val for key, val in (pair for pair in pairs if pair)}


def _rows_for(fm: "FieldMeta", value: Any) -> List[str]:
    """The rows a list or map field shows for a config value."""
    if fm.field_type == "map":
        return _map_to_rows(value)
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _is_default_value(val: Any, default_val: Any) -> bool:
    """True when ``val`` should be treated as the default and omitted from
    ``config.json`` (the minimal-config invariant).

    A value equal to the default is omitted. An emptied nullable field reads
    back as ``None``; treat that as the default when the default is itself
    empty (``""`` or ``None``) so we never persist a ``null`` for a field
    that would just fall back anyway.
    """
    if val == default_val:
        return True
    return val is None and default_val in (None, "")


def _select_choice(combo: QComboBox, key: str, value: Any) -> None:
    """Select ``value`` in a choice combo.

    A value the field does not list (a model served by a remote provider, a
    hand-edited value) is added as its own option and selected, with the
    value as read for its data, so a Save writes back what was read instead
    of the first option.
    """
    cur_str = str(value) if value not in (None, "") else ""
    idx = combo.findData(cur_str)
    if idx < 0 and cur_str:
        combo.addItem(cur_str, value)
        idx = combo.count() - 1
        debug_log(f"{key} keeps a value its options do not list", "settings")
    if idx >= 0:
        combo.setCurrentIndex(idx)


def _select_device(combo: QComboBox, key: str, value: Any) -> None:
    """Select ``value`` in a device combo, whose options carry device names.

    A stored index (any form the listener reads as one) selects the
    microphone it names, so a Save writes that microphone's name instead. An
    index that names no listed microphone is not kept: after a replug it can
    name another device, so the combo falls back to System Default, as it does
    for the words the listener reads as the system default. Any other value is
    a name: the listed microphone of exactly that name, or else its own option,
    so a Save writes the name back.
    """
    cur_str = str(value).strip() if value is not None else ""
    if cur_str.lower() in ("default", "system"):
        cur_str = ""
    idx = combo.findData(cur_str)
    if idx < 0 and cur_str:
        try:
            int(cur_str)
        except ValueError:
            combo.addItem(f"🎤 {cur_str} (by name)", value)
            idx = combo.count() - 1
            debug_log(f"{key} keeps a device set by name", "settings")
        else:
            name = _input_device_name(cur_str)
            idx = combo.findData(name) if name is not None else -1
            if idx < 0:
                debug_log(f"{key} names an index the list lacks, shown as System Default", "settings")
    if idx < 0:
        idx = combo.findData("")
    combo.setCurrentIndex(idx)


def _build_field_metadata() -> List[FieldMeta]:
    """Build the metadata registry for all user-facing config fields."""
    from jarvis.dictation.hotkeys import dictation_hotkey_choices

    fields = []

    def f(key, label, desc, cat, ftype, **kw):
        fields.append(FieldMeta(key=key, label=label, description=desc,
                                category=cat, field_type=ftype, **kw))

    # --- LLM & AI Models ---
    model_choices = [(mid, info["name"]) for mid, info in SUPPORTED_CHAT_MODELS.items()]
    f("ollama_chat_model", "Chat Model", "Primary LLM for conversations",
      "llm", "choice", choices=model_choices)
    f("ollama_embed_model", "Embedding Model", "Model for text embeddings",
      "llm", "str")
    f("ollama_base_url", "Ollama URL", "Ollama server base URL",
      "llm", "str")
    f("llm_chat_timeout_sec", "Chat Timeout", "Max seconds for chat responses",
      "llm", "float", min_val=10, max_val=600, step=10, suffix="s")
    f("llm_tools_timeout_sec", "Tools Timeout", "Max seconds for tool calls",
      "llm", "float", min_val=10, max_val=600, step=10, suffix="s")
    f("tool_router_timeout_sec", "Tool Router Timeout",
      "Max seconds tool routing and memory lookup wait for their model before falling back",
      "llm", "float", min_val=1, max_val=120, step=1, suffix="s")
    f("llm_embedding_timeout_sec", "Embedding Timeout", "Max seconds for embeddings",
      "llm", "float", min_val=5, max_val=300, step=5, suffix="s")
    f("llm_profile_select_timeout_sec", "Profile Select Timeout",
      "Max seconds for profile selection",
      "llm", "float", min_val=5, max_val=120, step=5, suffix="s")
    f("intent_judge_model", "Intent Judge Model",
      "Model for intent classification",
      "llm", "choice", choices=model_choices)
    f("intent_judge_timeout_sec", "Intent Judge Timeout",
      "Max seconds for intent judgement",
      "llm", "float", min_val=1, max_val=30, step=0.5, suffix="s")
    f("llm_thinking_enabled", "Chat Thinking Mode",
      "Let the chat model think/reason before answering (slower but may improve quality)",
      "llm", "bool")
    f("intent_judge_thinking_enabled", "Intent Judge Thinking Mode",
      "Let the intent judge think before classifying (adds latency to wake detection)",
      "llm", "bool")

    # --- LLM Provider ---
    # Selects which local runtime serves the LLM. The connection and model
    # fields below are nullable: leaving them empty falls back to the Ollama
    # settings on the "LLM & AI Models" page, so a default (Ollama) install
    # never needs to touch this page.
    f("llm_provider", "Provider", "Which runtime serves the LLM (Anthropic is remote)",
      "llm_provider", "choice",
      choices=[("ollama", "Ollama (local)"),
               ("openai_compatible", "OpenAI-compatible server"),
               ("anthropic", "Anthropic (Claude API, remote)")])
    f("llm_base_url", "Base URL",
      "OpenAI-compatible server URL (e.g. http://localhost:1234/v1 for LM Studio). "
      "Leave empty to use the Ollama URL. Not used by Anthropic.",
      "llm_provider", "str", nullable=True)
    f("llm_api_key_env", "API Key Variable",
      "Name of the environment variable holding the provider's key, so the "
      "key never sits in config.json. Wins over the API Key field when set.",
      "llm_provider", "str", nullable=True)
    f("llm_api_key", "API Key",
      "The provider's key, if it requires one and no variable is named above. "
      "Leave empty for none.",
      "llm_provider", "password", nullable=True)
    f("llm_chat_model", "Chat Model",
      "Model name the provider serves (e.g. claude-haiku-5-5 on Anthropic). "
      "Left empty, the Ollama chat model's name is sent, which a remote "
      "provider does not know.",
      "llm_provider", "str", nullable=True)
    f("embedding_provider", "Embedding Provider",
      "Runtime for embeddings. Leave on 'Same as chat provider' unless your "
      "chat runtime has no embeddings endpoint (then route them to Ollama). "
      "Anthropic has none, so with it 'Same as chat provider' means Ollama.",
      "llm_provider", "choice",
      choices=[("", "Same as chat provider"),
               ("ollama", "Ollama (local)"),
               ("openai_compatible", "OpenAI-compatible server")])
    f("embedding_base_url", "Embedding Base URL",
      "Override base URL for embeddings. Leave empty to inherit from the "
      "chat provider (or the Ollama URL).",
      "llm_provider", "str", nullable=True)
    f("embedding_api_key", "Embedding API Key",
      "Override bearer token for embeddings. Leave empty to inherit the chat key.",
      "llm_provider", "password", nullable=True)
    f("embedding_model", "Embedding Model",
      "Embedding model name. Leave empty to use the Ollama embedding model.",
      "llm_provider", "str", nullable=True)

    # --- Text-to-Speech ---
    f("tts_enabled", "Enable TTS", "Enable text-to-speech output",
      "tts", "bool")
    f("tts_engine", "TTS Engine", "Speech synthesis engine",
      "tts", "choice", choices=[
          ("piper", "Piper (Fast Neural)"),
          ("kokoro", "Kokoro (Ultra-Natural Neural)"),
          ("kyutai", "Kyutai (Most Natural, NVIDIA GPU)"),
          ("chatterbox", "Chatterbox (Voice Cloning)"),
      ])
    f("tts_rate", "Speech Rate", "Words per minute (200 = normal)",
      "tts", "int", min_val=80, max_val=400, step=10, suffix="WPM", nullable=True)

    # --- Piper TTS ---
    f("tts_piper_length_scale", "Speed Scale",
      "Speech speed: <1.0 faster, >1.0 slower",
      "piper", "float", min_val=0.1, max_val=3.0, step=0.05)
    f("tts_piper_noise_scale", "Audio Variation",
      "Higher = more expressive",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_piper_noise_w", "Phoneme Width Variation",
      "Higher = more lively rhythm",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_piper_sentence_silence", "Sentence Silence",
      "Pause after each sentence",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05, suffix="s")
    f("tts_piper_model_path", "Custom Voice Model",
      "Path to .onnx voice model, spoken for every language not listed under "
      "Voice per Language (leave empty for default)",
      "piper", "str", nullable=True)
    f("tts_piper_voices", "Voice per Language",
      "Which Piper voice speaks which language, one 'language -> voice' per row. "
      "The voice follows the language of each reply: the language she is set to "
      "answer in, or the one she heard when that is left on auto. A voice is a "
      "path to a .onnx model or a Piper voice name, downloaded on first use. "
      "A language outside French, English, Spanish, German, Italian, Dutch, "
      "Portuguese, Polish, Russian, Turkish and Chinese must be written as its "
      "ISO 639-1 code (ja, sv), the code the speech recogniser reports: a name "
      "such as Japanese is not recognised on auto.",
      "piper", "map", example="fr -> fr_FR-siwis-medium")
    f("tts_piper_speaker", "Speaker ID",
      "Speaker index for multi-speaker models",
      "piper", "int", min_val=0, max_val=99, nullable=True)

    # --- Kokoro TTS ---
    f("tts_kokoro_voice", "Voice", "Kokoro voice ID or blend (e.g. ff_siwis, "
      "ff_siwis,af_bella or weighted ff_siwis:0.8,af_bella:0.2)",
      "kokoro", "str")
    f("tts_kokoro_lang_code", "Language Code",
      "Kokoro language code — must match the voice's language "
      "(e.g. f for French, a for American English)",
      "kokoro", "str")
    f("tts_kokoro_speed", "Speed", "Speech speed scale (1.0 = normal)",
      "kokoro", "float", min_val=0.5, max_val=2.0, step=0.05)

    # --- Kyutai TTS ---
    f("tts_kyutai_voice", "Voice",
      "Name of a voice in the kyutai/tts-voices repository (e.g. "
      "cml-tts/fr/577_394_000070-0001_enhanced.wav) or the path of a "
      ".safetensors voice file",
      "kyutai", "str")

    # --- Visage ---
    #
    # Turning the face on fetches about 2.2 GB of model files the first time,
    # and the portrait is a picture of a face: both belong where he sees them.
    f("face_enabled", "Visage parlant",
      "Anime le portrait avec sa voix, dans la fenêtre du visage (👤 Show Face). "
      "Demande la voix Kyutai, une carte NVIDIA et une installation depuis les "
      "sources. Au premier lancement, environ 2,2 Go de modèles sont téléchargés "
      "depuis Hugging Face ; ensuite tout tourne sur cette machine",
      "face", "bool")
    f("face_portrait_path", "Portrait",
      "Chemin d'une image fixe d'un seul visage, vu de face. Elle reste sur cette "
      "machine",
      "face", "str")
    f("face_framing", "Cadrage",
      "Ce que la fenêtre montre du portrait animé",
      "face", "choice",
      choices=[("head", "Toute la tête"), ("face", "Visage rapproché")])

    # --- Chatterbox TTS ---
    f("tts_chatterbox_device", "Device",
      "Compute device for Chatterbox",
      "chatterbox", "choice",
      choices=[("cuda", "CUDA (GPU)"), ("auto", "Auto"), ("cpu", "CPU")])
    f("tts_chatterbox_exaggeration", "Exaggeration",
      "Emotion exaggeration (0.0–1.0+)",
      "chatterbox", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_chatterbox_cfg_weight", "CFG Weight",
      "Quality/speed trade-off",
      "chatterbox", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_chatterbox_audio_prompt", "Voice Clone Audio",
      "Path to audio file for voice cloning (leave empty to disable)",
      "chatterbox", "str", nullable=True)

    # --- Voice Input ---
    f("voice_device", "Input Device",
      "Microphone device (name or index). Leave empty for system default.",
      "voice_input", "device")
    f("sample_rate", "Sample Rate",
      "Audio sample rate in Hz",
      "voice_input", "choice",
      choices=[("16000", "16000 Hz"), ("44100", "44100 Hz"), ("48000", "48000 Hz")])
    f("voice_min_energy", "Min Energy",
      "Minimum audio energy to register voice",
      "voice_input", "float", min_val=0.0, max_val=1.0, step=0.005)
    f("voice_echo_cancellation", "Echo Cancellation",
      "Take her own voice out of what the microphone hears, on this machine "
      "(a mono microphone at 8, 16, 32 or 48 kHz)",
      "voice_input", "bool")

    # --- Wake Word ---
    f("wake_word", "Wake Word",
      "Primary wake word to activate Jarvis",
      "wake", "str")
    f("wake_fuzzy_ratio", "Fuzzy Match Ratio",
      "How loosely to match the wake word (0.0–1.0)",
      "wake", "float", min_val=0.5, max_val=1.0, step=0.01)
    # --- Whisper ---
    whisper_choices = [
        (mid, f"{info['name']} (English only)" if mid.endswith(".en") else info["name"])
        for mid, info in SUPPORTED_WHISPER_MODELS.items()
    ]
    f("whisper_model", "Model Size",
      "Whisper model size (tiny/base/small/medium/large)",
      "whisper", "choice", choices=whisper_choices)
    f("whisper_backend", "Backend",
      "Speech recognition backend",
      "whisper", "choice",
      choices=[("auto", "Auto"), ("mlx", "MLX (Apple Silicon)"),
               ("faster-whisper", "Faster Whisper")])
    f("whisper_device", "Compute Device",
      "Device for Whisper inference",
      "whisper", "choice",
      choices=[("auto", "Auto"), ("cuda", "CUDA (GPU)"), ("cpu", "CPU")])
    f("whisper_compute_type", "Compute Type",
      "Quantisation level for inference",
      "whisper", "choice",
      choices=[("int8", "INT8 (Fast)"), ("float16", "Float16"), ("float32", "Float32")])
    f("whisper_vad", "Use VAD Filter",
      "Filter audio with VAD before transcription",
      "whisper", "bool")
    f("whisper_min_confidence", "Min Confidence",
      "Filter low-confidence segments (hallucination guard)",
      "whisper", "float", min_val=0.0, max_val=1.0, step=0.05)
    f("whisper_no_speech_threshold", "No-Speech Threshold",
      "Reject segments where no_speech_prob is at or above this value (filters hallucinations during silence)",
      "whisper", "float", min_val=0.0, max_val=1.0, step=0.05)
    f("whisper_language", "Language",
      "The one language you speak to her. Whisper then transcribes only that one, "
      "which stops the phrases it invents out of silence in other languages. "
      "Detect: it guesses the language of each sentence",
      "whisper", "choice",
      choices=[("", "Detect")] + [(code, code) for code in WHISPER_LANGUAGES])
    f("whisper_vocabulary", "Names to Know",
      "Names Whisper should spell your way (places, people, products). "
      "Your weather city is included on its own. Keep it short: each name "
      "also attracts words that sound like it",
      "whisper", "list", example="Ostrevane")

    # --- VAD ---
    f("vad_enabled", "Enable VAD",
      "Use Voice Activity Detection",
      "vad", "bool")
    f("vad_aggressiveness", "Aggressiveness",
      "VAD aggressiveness (0=least, 3=most aggressive)",
      "vad", "int", min_val=0, max_val=3)
    f("endpoint_silence_ms", "Endpoint Silence",
      "Silence duration to end an utterance",
      "vad", "int", min_val=100, max_val=5000, step=50, suffix="ms")
    f("max_utterance_ms", "Max Utterance",
      "Maximum single utterance duration",
      "vad", "int", min_val=1000, max_val=60000, step=1000, suffix="ms")
    f("tts_max_utterance_ms", "Max Utterance (During TTS)",
      "Shorter timeout during TTS for quick stop detection",
      "vad", "int", min_val=500, max_val=10000, step=500, suffix="ms")

    # --- Timing & Windows ---
    f("voice_block_seconds", "Block Duration",
      "Audio block size for processing",
      "timing", "float", min_val=0.5, max_val=10.0, step=0.5, suffix="s")
    f("voice_collect_seconds", "Collect Window",
      "Silence that ends your question (longer delays every answer)",
      "timing", "float", min_val=1.0, max_val=30.0, step=0.5, suffix="s")
    f("voice_question_wait_seconds", "Wait for a Question",
      "Silence allowed before you begin a question, after the wake word "
      "said alone (never less than the Collect Window)",
      "timing", "float", min_val=1.0, max_val=30.0, step=0.5, suffix="s")
    f("voice_max_collect_seconds", "Max Collect Window",
      "Maximum time to collect continuous speech",
      "timing", "float", min_val=10.0, max_val=600.0, step=10, suffix="s")
    f("hot_window_enabled", "Hot Window",
      "Enable follow-up window after responses",
      "timing", "bool")
    f("hot_window_seconds", "Hot Window Duration",
      "Duration of follow-up window",
      "timing", "float", min_val=1.0, max_val=30.0, step=0.5, suffix="s")
    f("transcript_buffer_duration_sec", "Transcript Buffer",
      "Duration of rolling transcript history for intent judging",
      "timing", "float", min_val=10, max_val=600, step=10, suffix="s")

    # --- Memory & Dialogue ---
    f("dialogue_memory_timeout", "Memory & Diary Window",
      "Pause that ends a conversation, and interval of the forced diary updates",
      "memory", "float", min_val=30, max_val=3600, step=30, suffix="s")
    f("dialogue_context_max_chars", "Conversation Read Word for Word",
      "Characters of the current conversation the model reads word for word; "
      "what came before reaches it as the diary's summary (0 = what the model's "
      "window holds: less for a model run on this machine)",
      "memory", "int", min_val=0, max_val=64000, step=1000, suffix=" chars")
    f("memory_enrichment_max_results", "Enrichment Results",
      "Max memory results for context enrichment",
      "memory", "int", min_val=1, max_val=50)
    f("memory_enrichment_source", "Enrichment Source",
      "Which memory system enriches replies: all (diary + graph), diary only, or graph only",
      "memory", "choice", choices=[("diary", "Diary only"), ("graph", "Graph only"), ("all", "All (diary + graph)")])
    f("memory_extractor_model", "Memory Lookup Model",
      "Model that reads each question for the keywords and dates memory is "
      "searched with. Empty = the tool router's model. A name your provider "
      "serves (vendor/model, or claude-... on Anthropic) runs there; a local "
      "tag (qwen2.5:3b) runs on local Ollama when it is reachable, otherwise "
      "the chat model is used",
      "memory", "str")
    f("tool_carryover_max_turns", "Tool Carryover Turns",
      "How many prior replies' tool results to keep visible for follow-up questions",
      "memory", "int", min_val=0, max_val=10)
    f("tool_carryover_per_entry_chars", "Tool Carryover Length",
      "Chars kept per carried-over tool result (a fence cut open is closed again, past this cap)",
      "memory", "int", min_val=200, max_val=8000, step=100)
    f("agentic_max_turns", "Agentic Max Turns",
      "Maximum turns in agentic tool-use loops",
      "memory", "int", min_val=1, max_val=30)

    # --- Location ---
    f("location_enabled", "Enable Location",
      "Allow location-aware responses",
      "location", "bool")
    f("location_auto_detect", "Auto-Detect",
      "Automatically detect location from IP",
      "location", "bool")
    f("location_cache_minutes", "Cache Duration",
      "Minutes to cache location data",
      "location", "int", min_val=1, max_val=1440, step=5, suffix="min")
    f("location_ip_address", "IP Address Override",
      "Manual IP for geolocation (leave empty for auto)",
      "location", "str", nullable=True)
    f("location_cgnat_resolve_public_ip", "CGNAT Resolve",
      "Resolve public IP when behind CGNAT",
      "location", "bool")

    # --- Features ---
    f("web_search_enabled", "Web Search",
      "Enable web search tool",
      "features", "bool")
    f("brave_search_api_key", "Brave Search API Key",
      "Optional. When set, Brave is used as the primary fallback if DuckDuckGo "
      "is blocked. Free tier: 2,000 queries/month at api.search.brave.com.",
      "features", "str", nullable=True)
    f("wikipedia_fallback_enabled", "Wikipedia Fallback",
      "Use Wikipedia as a last-resort source when other search engines fail. "
      "No key, no account, privacy-light.",
      "features", "bool")
    f("agenda_source", "Agenda Source",
      "Where your calendar is read from: the path of an .ics file, or the "
      "private https:// iCal address of your calendar. Read-only. Leave "
      "empty to keep the agenda tool off. The address is a secret: whoever "
      "holds it can read your calendar.",
      "features", "str", nullable=True)
    f("low_power_mode", "Low Power Mode",
      "Reduce background LLM residency and skip LLM startup warmup",
      "features", "bool")
    f("tune_enabled", "Thinking Tune and Chime",
      "Play a soft tune while Jarvis thinks, and a short chime when it takes "
      "your question while it is still speaking",
      "features", "bool")
    f("update_check_enabled", "Check for Updates at Startup",
      "Ask GitHub for a newer release a few seconds after the app opens. "
      "Off, the app does not check for updates on its own; Check for Updates in the tray "
      "menu still works when you ask",
      "features", "bool")
    f("restart_on_new_code", "Restart on New Code",
      "Run from a source checkout, restart Jarvis on a new commit (a pull, a merge, "
      "a branch switch) once it has had nothing to do for a minute. Off, it runs the "
      "code it started with until you restart it",
      "features", "bool")
    f("dictation_enabled", "Dictation Mode",
      "Hold a hotkey to record speech, release to paste transcription into any app",
      "features", "bool")
    f("dictation_hotkey", "Dictation Hotkey",
      "Key combination to hold for dictation. Double-tap for hands-free mode.",
      "features", "choice", choices=dictation_hotkey_choices())
    f("dictation_filler_removal", "Filler Word Removal",
      "Use the local LLM to remove filler words (um, uh, like) from dictation output",
      "features", "bool")
    f("dictation_thinking_enabled", "Dictation Thinking Mode",
      "Let the LLM think when cleaning dictation (adds latency after each dictation)",
      "features", "bool")
    f("dictation_custom_dictionary", "Custom Dictionary",
      "Correction rules for dictation. Use 'wrong -> right' format (e.g. 'Jarvice -> Jarvis')",
      "features", "list", example="wrong -> right")

    # --- Permissions ---
    #
    # Which tools Yuba may run on her own lives in yuba/outils.md, which
    # she generates from your own catalogue and never rewrites. These are
    # only the timings and the model that reads a spoken answer. There is
    # deliberately no setting that lets a spoken answer approve a
    # destructive action: a false no costs a turn, a false yes costs a
    # file.
    f("confirmation_ttl_sec", "Délai de décision",
      "Combien de temps une carte reste répondable avant d'expirer",
      "confirmation", "float", min_val=15, max_val=900, step=15, suffix="s")
    f("confirmation_hot_window_sec", "Écoute après la question",
      "Combien de temps elle écoute ta réponse parlée, sans mot-clé",
      "confirmation", "float", min_val=3, max_val=60, step=1, suffix="s")
    f("confirmation_model", "Modèle qui lit ta réponse",
      "Vide = le petit modèle déjà chaud. Mets-en un local pour garder "
      "cette lecture hors du réseau",
      "confirmation", "str")
    f("confirmation_timeout_sec", "Délai de ce modèle",
      "Passé ce délai, la réponse est traitée comme illisible — jamais "
      "comme un accord",
      "confirmation", "float", min_val=2, max_val=30, step=1, suffix="s")

    # --- Routines ---
    #
    # What each routine may reach lives in yuba/routines.md, one block
    # per routine, and is not settable from here: an envelope is a
    # sentence about one routine, not a number that applies to all of
    # them. These are the master switch and the two limits that decide
    # when she gives up on an occurrence and when she gives up on a
    # routine.
    # A reminder speaks at a time he is not necessarily at the machine
    # for, so the master switch belongs somewhere he can find it —
    # `routines_enabled` next door has had one all along. `reminder_model`
    # is here for a second reason: the reminder chain deliberately skips
    # the cloud-safe rewrite, so pinning a local model is how the goal
    # judge and the journal stay on this machine, and how the time is read
    # here when the chat is too. A privacy control nobody can find is a
    # privacy control nobody uses.
    f("reminders_enabled", "Rappels",
      "Ce qu'elle te dit à l'heure dite. Coupé, rien ne part, "
      "et rien n'est perdu",
      "reminders", "bool")
    f("reminder_model", "Modèle des rappels",
      "Lit l'heure dans ta phrase quand le chat tourne sur ta machine ou "
      "ton réseau. Avec un chat dans le cloud, c'est lui qui la lit : ta "
      "phrase y est déjà partie. Épinglé, il garde aussi tes objectifs et "
      "ton journal sur ta machine ou ton réseau",
      "reminders", "str")
    f("reminder_default_hour", "Heure par défaut",
      "Quand tu nommes un jour sans heure. Elle te le dit à voix haute "
      "plutôt que de le choisir en silence",
      "reminders", "int", min_val=0, max_val=23, step=1, suffix="h")
    f("reminder_late_grace_sec", "Retard avant excuse",
      "Au-delà, elle le dit quand même, en précisant de combien elle est "
      "en retard. Elle ne l'abandonne jamais",
      "reminders", "float", min_val=0, max_val=86400, step=300, suffix="s")
    f("routines_enabled", "Routines",
      "Ce qu'elle fait toute seule, à heure fixe. Coupé, aucune ne part, "
      "et aucune n'est perdue",
      "routines", "bool")
    f("routine_late_grace_sec", "Retard acceptable",
      "Au-delà, le passage est sauté plutôt que fait à contretemps. "
      "Jamais plus que l'écart entre deux passages",
      "routines", "float", min_val=0, max_val=86400, step=900, suffix="s")
    f("routine_max_steriles", "Passages à vide avant arrêt",
      "Combien de fois de suite elle peut ne rien produire avant de "
      "s'arrêter. « Rien à signaler » ne compte pas : c'est elle qui "
      "fonctionne",
      "routines", "int", min_val=1, max_val=100, step=1)

    # --- Projets ---
    #
    # Handing a project to Claude Code sends its code to Anthropic, so the
    # folder is empty, and the feature off, until he names one here. The
    # same folder is the one whose git history projectActivity reads.
    f("claude_code_projects_dir", "Dossier des projets",
      "Ses sous-dossiers peuvent être confiés à Claude Code, qui lit et "
      "modifie leur code chez Anthropic, et elle peut lire leur historique "
      "git (titres des commits, noms des fichiers). Vide = désactivé",
      "projets", "str")
    f("claude_code_command", "Commande Claude Code",
      "Le nom de l'exécutable (claude) ou son chemin complet",
      "projets", "str")
    f("claude_code_timeout_sec", "Durée maximale d'une tâche",
      "Au-delà, le travail est arrêté et elle te dit pourquoi",
      "projets", "float", min_val=60, max_val=7200, step=60, suffix="s")

    # --- Satellites ---
    f("satellite_enabled", "Appareils vocaux",
      "Laisse un petit appareil de ton réseau local (un robot StackChan, une "
      "carte sous firmware xiaozhi) lui parler et la faire parler. S'il a une "
      "caméra, les photos que tu acceptes vont au modèle du chat, dans le "
      "cloud si le tien y est. Coupé, aucun port n'est ouvert",
      "satellites", "bool")
    f("satellite_voice_port", "Port de la voix",
      "Celui par lequel passe la conversation",
      "satellites", "int", min_val=1024, max_val=65535, step=1)
    f("satellite_config_port", "Port de configuration",
      "Celui de l'adresse écrite dans l'appareil",
      "satellites", "int", min_val=1024, max_val=65535, step=1)

    # --- Advanced ---
    f("echo_energy_threshold", "Echo Energy Threshold",
      "Threshold for echo detection",
      "advanced", "float", min_val=0.0, max_val=10.0, step=0.1)
    f("echo_tolerance", "Echo Tolerance",
      "Time tolerance for echo detection",
      "advanced", "float", min_val=0.0, max_val=2.0, step=0.05, suffix="s")
    f("latency_journal_enabled", "Latency Journal",
      "Record how long each spoken exchange takes, stage by stage (durations only, never text)",
      "advanced", "bool")
    f("latency_journal_days", "Latency Journal Retention",
      "Days to keep the latency journal",
      "advanced", "int", min_val=1, max_val=365, step=1, suffix="days")

    return fields


FIELD_METADATA = _build_field_metadata()


# ---------------------------------------------------------------------------
# Audio device enumeration
# ---------------------------------------------------------------------------

def get_input_devices() -> List[tuple[str, str]]:
    """Return list of (value, display_name) for available audio input devices.

    The value is the device name, which a replug cannot move onto another
    device the way it moves an index. Windows lists one microphone under each
    of its audio systems; each name is listed once, since every entry would
    save the same value. Returns [("", "System Default")] if sounddevice is
    not available.

    The list is read under ``portaudio_lock``: in the bundled app the
    listener shares this process and may be reading it afresh.
    """
    devices: List[tuple[str, str]] = [("", "🔧 System Default")]
    try:
        import sounddevice as sd
        from jarvis.utils.audio_lock import portaudio_lock
        with portaudio_lock:
            listed = sd.query_devices()
        for idx, dev in enumerate(listed):
            try:
                max_in = int(dev.get("max_input_channels", 0))
            except Exception:
                max_in = 0
            if max_in > 0:
                name = str(dev.get("name") or f"Device {idx}").strip()
                if all(value != name for value, _ in devices):
                    devices.append((name, f"🎤 {name}"))
    except Exception as e:
        debug_log(f"could not enumerate audio devices: {e}", "settings")
    return devices


def _input_device_name(index: str) -> Optional[str]:
    """The name of the microphone a stored index selects, or None."""
    try:
        import sounddevice as sd
        from jarvis.utils.audio_lock import portaudio_lock
        from jarvis.utils.audio_stream import resolve_input_device
        with portaudio_lock:
            devices = sd.query_devices()
        return str(devices[resolve_input_device(index, lambda: devices)]["name"]).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Widget builders
# ---------------------------------------------------------------------------

class SettingsWindow(QDialog):
    """Auto-generated settings UI driven by config field metadata."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Jarvis Settings")
        self.setMinimumSize(780, 560)
        self.resize(840, 620)
        self._widgets: Dict[str, Any] = {}  # key -> widget
        self._config_path = default_config_path()
        self._current_config = _load_json(self._config_path)
        self._defaults = get_default_config()
        self._merged = {**self._defaults, **self._current_config}

        apply_theme(self)
        self._build_ui()

    # -- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header
        header = QLabel("⚙️ Settings")
        header.setObjectName("title")
        layout.addWidget(header)

        subtitle = QLabel("Changes are saved to config.json. Restart Jarvis to apply.")
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)

        # Sidebar + content area
        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)

        # Category sidebar
        self._sidebar = QListWidget()
        self._sidebar.setFixedWidth(200)
        self._sidebar.setIconSize(QSize(0, 0))
        content_layout.addWidget(self._sidebar)

        # Stacked content pages
        self._pages = QStackedWidget()
        content_layout.addWidget(self._pages, 1)

        # Build pages from categories
        fields_by_cat: Dict[str, List[FieldMeta]] = {}
        for fm in FIELD_METADATA:
            fields_by_cat.setdefault(fm.category, []).append(fm)

        for cat_key, cat_label in CATEGORIES:
            if cat_key == "mcps":
                page = self._build_mcp_page()
            else:
                cat_fields = fields_by_cat.get(cat_key, [])
                if not cat_fields:
                    continue
                page = self._build_category_tab(cat_fields)
            self._pages.addWidget(page)

            item = QListWidgetItem(cat_label)
            item.setSizeHint(QSize(0, 40))
            self._sidebar.addItem(item)

        self._sidebar.currentRowChanged.connect(self._pages.setCurrentIndex)
        self._sidebar.setCurrentRow(0)

        layout.addLayout(content_layout, 1)

        # Button row
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)

        reset_btn = QPushButton("↩️ Reset to Defaults")
        reset_btn.setObjectName("danger")
        reset_btn.clicked.connect(self._on_reset)
        btn_layout.addWidget(reset_btn)

        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        save_btn = QPushButton("💾 Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)

        layout.addLayout(btn_layout)

    def _build_category_tab(self, fields: List[FieldMeta]) -> QWidget:
        """Build a scrollable form for a category's fields."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        container = QWidget()
        form = QFormLayout(container)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(14)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        for fm in fields:
            widget = self._create_widget(fm)
            self._widgets[fm.key] = widget

            # Label with tooltip
            label = QLabel(fm.label)
            label.setToolTip(fm.description)
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

            form.addRow(label, widget)

        # Spacer at bottom
        form.addRow(QLabel(""), QLabel(""))

        scroll.setWidget(container)
        return scroll

    def _create_widget(self, fm: FieldMeta) -> QWidget:
        """Create the appropriate input widget for a field."""
        current = self._merged.get(fm.key)

        if fm.field_type == "bool":
            w = QCheckBox()
            w.setChecked(bool(current))
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "int":
            if fm.nullable:
                return self._create_nullable_int(fm, current)
            w = QSpinBox()
            w.setMinimum(int(fm.min_val) if fm.min_val is not None else -999999)
            w.setMaximum(int(fm.max_val) if fm.max_val is not None else 999999)
            w.setSingleStep(int(fm.step) if fm.step else 1)
            if fm.suffix:
                w.setSuffix(f" {fm.suffix}")
            try:
                w.setValue(int(current) if current is not None else 0)
            except (TypeError, ValueError):
                w.setValue(0)
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "float":
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setMinimum(fm.min_val if fm.min_val is not None else -999999.0)
            w.setMaximum(fm.max_val if fm.max_val is not None else 999999.0)
            w.setSingleStep(fm.step if fm.step else 0.1)
            if fm.suffix:
                w.setSuffix(f" {fm.suffix}")
            try:
                w.setValue(float(current) if current is not None else 0.0)
            except (TypeError, ValueError):
                w.setValue(0.0)
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "choice":
            w = QComboBox()
            for val, display in (fm.choices or []):
                w.addItem(display, val)
            _select_choice(w, fm.key, current)
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "device":
            w = QComboBox()
            devices = get_input_devices()
            for val, display in devices:
                w.addItem(display, val)
            _select_device(w, fm.key, current)
            w.setToolTip(fm.description)
            return w

        if fm.field_type in ("list", "map"):
            return self._create_list_widget(fm, current)

        if fm.field_type == "password":
            w = QLineEdit()
            w.setEchoMode(QLineEdit.EchoMode.Password)
            w.setText(str(current) if current not in (None, "") else "")
            if fm.nullable:
                w.setPlaceholderText("Leave empty for none")
            w.setToolTip(fm.description)
            return w

        # Default: string field
        w = QLineEdit()
        w.setText(str(current) if current not in (None, "") else "")
        if fm.nullable:
            w.setPlaceholderText("Leave empty for default")
        w.setToolTip(fm.description)
        return w

    def _create_nullable_int(self, fm: FieldMeta, current: Any) -> QWidget:
        """Create a combo + spinbox for an int field that can be None."""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        check = QCheckBox("Custom")
        spin = QSpinBox()
        spin.setMinimum(int(fm.min_val) if fm.min_val is not None else 0)
        spin.setMaximum(int(fm.max_val) if fm.max_val is not None else 999999)
        spin.setSingleStep(int(fm.step) if fm.step else 1)
        if fm.suffix:
            spin.setSuffix(f" {fm.suffix}")

        has_value = current is not None
        check.setChecked(has_value)
        spin.setEnabled(has_value)
        try:
            spin.setValue(int(current) if has_value else 0)
        except (TypeError, ValueError):
            spin.setValue(0)

        check.toggled.connect(spin.setEnabled)

        layout.addWidget(check)
        layout.addWidget(spin, 1)

        # Store both widgets for value extraction
        container._check = check  # type: ignore[attr-defined]
        container._spin = spin  # type: ignore[attr-defined]
        container.setToolTip(fm.description)
        return container

    def _create_list_widget(self, fm: FieldMeta, current: Any) -> QWidget:
        """Create a list editor with add/remove buttons."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        list_w = QListWidget()
        list_w.setMinimumHeight(100)
        list_w.setMaximumHeight(160)
        list_w.setToolTip(fm.description)

        # Populate with current values
        for row in _rows_for(fm, current):
            list_w.addItem(row)

        layout.addWidget(list_w)

        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(6)

        add_btn = QPushButton("+ Add")
        edit_btn = QPushButton("✏️ Edit")
        remove_btn = QPushButton("− Remove")
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(edit_btn)
        btn_layout.addWidget(remove_btn)
        btn_layout.addStretch()

        layout.addLayout(btn_layout)

        def _valid(text: str) -> bool:
            """A map row must name a key and a value, or it would be dropped
            on save without a word."""
            if fm.field_type == "map" and _parse_map_row(text) is None:
                QMessageBox.warning(
                    self, "⚠️ Not a valid row",
                    f"Write it as 'language {_MAP_ARROW} voice', "
                    f"for example '{fm.example}'.",
                )
                return False
            return True

        def _on_add():
            text, ok = QInputDialog.getText(
                self, f"Add {fm.label}",
                f"Enter value (e.g. '{fm.example}'):",
            )
            if ok and text.strip() and _valid(text.strip()):
                list_w.addItem(text.strip())

        def _on_edit():
            item = list_w.currentItem()
            if item is None:
                return
            text, ok = QInputDialog.getText(
                self, f"Edit {fm.label}",
                "Edit value:",
                text=item.text(),
            )
            if ok and text.strip() and _valid(text.strip()):
                item.setText(text.strip())

        def _on_remove():
            row = list_w.currentRow()
            if row >= 0:
                list_w.takeItem(row)

        add_btn.clicked.connect(_on_add)
        edit_btn.clicked.connect(_on_edit)
        remove_btn.clicked.connect(_on_remove)

        # Store the list widget for value extraction
        container._list_widget = list_w  # type: ignore[attr-defined]
        return container

    # -- MCP management page ------------------------------------------------

    def _build_mcp_page(self) -> QWidget:
        """Build the MCP servers management page."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header
        desc = QLabel(
            "MCP (Model Context Protocol) servers give Jarvis extra tools — "
            "file access, web search, databases, and more."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        layout.addWidget(desc)

        # Server list
        self._mcp_list = QListWidget()
        self._mcp_list.setMinimumHeight(180)
        self._mcp_list.setMaximumHeight(300)
        layout.addWidget(self._mcp_list)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(6)

        add_catalogue_btn = QPushButton("📦 Add from Catalogue")
        add_catalogue_btn.setToolTip("Pick from a list of popular MCP servers")
        add_catalogue_btn.clicked.connect(self._on_mcp_add_catalogue)
        btn_layout.addWidget(add_catalogue_btn)

        add_custom_btn = QPushButton("+ Add Custom")
        add_custom_btn.setToolTip("Manually configure an MCP server")
        add_custom_btn.clicked.connect(self._on_mcp_add_custom)
        btn_layout.addWidget(add_custom_btn)

        edit_btn = QPushButton("✏️ Edit")
        edit_btn.clicked.connect(self._on_mcp_edit)
        btn_layout.addWidget(edit_btn)

        remove_btn = QPushButton("− Remove")
        remove_btn.clicked.connect(self._on_mcp_remove)
        btn_layout.addWidget(remove_btn)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Details panel for selected server
        self._mcp_detail = QLabel("")
        self._mcp_detail.setWordWrap(True)
        self._mcp_detail.setStyleSheet(
            "background-color: #12141a; border: 1px solid #27272a; "
            "border-radius: 8px; padding: 12px; color: #a1a1aa; font-size: 12px;"
        )
        self._mcp_detail.setMinimumHeight(60)
        layout.addWidget(self._mcp_detail)

        self._mcp_list.currentRowChanged.connect(self._on_mcp_selection_changed)

        # Populate from current config
        self._mcp_configs: Dict[str, Dict] = dict(self._merged.get("mcps", {}) or {})
        self._refresh_mcp_list()

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _refresh_mcp_list(self) -> None:
        """Refresh the MCP server list widget from the in-memory dict."""
        self._mcp_list.clear()
        for name, cfg in self._mcp_configs.items():
            catalogue_entry = CATALOGUE_BY_NAME.get(name)
            if catalogue_entry:
                display = f"{catalogue_entry.display_name}  ({name})"
            else:
                display = f"🔌 {name}"
            self._mcp_list.addItem(display)
        if self._mcp_list.count() == 0:
            self._mcp_detail.setText("No MCP servers configured. Add one to extend Jarvis's capabilities.")
        else:
            self._mcp_list.setCurrentRow(0)

    def _on_mcp_selection_changed(self, row: int) -> None:
        """Update the detail panel when an MCP server is selected."""
        if row < 0 or row >= len(self._mcp_configs):
            self._mcp_detail.setText("")
            return
        name = list(self._mcp_configs.keys())[row]
        cfg = self._mcp_configs[name]
        command = cfg.get("command", "")
        args = " ".join(str(a) for a in cfg.get("args", []))
        env_keys = ", ".join(cfg.get("env", {}).keys()) if cfg.get("env") else "none"
        self._mcp_detail.setText(
            f"<b>Name:</b> {name}<br>"
            f"<b>Command:</b> {command}<br>"
            f"<b>Args:</b> {args}<br>"
            f"<b>Env vars:</b> {env_keys}"
        )

    def _on_mcp_add_catalogue(self) -> None:
        """Show a dialog to pick from the curated catalogue."""
        dlg = _MCPCatalogueDialog(self._mcp_configs, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for entry, extra_env in dlg.selected_entries_with_env():
                self._mcp_configs[entry.name] = entry.to_config(extra_env=extra_env)
            self._refresh_mcp_list()

    def _on_mcp_add_custom(self) -> None:
        """Show a dialog to manually add an MCP server."""
        dlg = _MCPEditDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            name, cfg = dlg.get_result()
            if name:
                self._mcp_configs[name] = cfg
                self._refresh_mcp_list()

    def _on_mcp_edit(self) -> None:
        """Edit the selected MCP server."""
        row = self._mcp_list.currentRow()
        if row < 0:
            return
        name = list(self._mcp_configs.keys())[row]
        cfg = self._mcp_configs[name]
        dlg = _MCPEditDialog(name=name, config=cfg, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_name, new_cfg = dlg.get_result()
            if new_name:
                if new_name != name:
                    del self._mcp_configs[name]
                self._mcp_configs[new_name] = new_cfg
                self._refresh_mcp_list()

    def _on_mcp_remove(self) -> None:
        """Remove the selected MCP server."""
        row = self._mcp_list.currentRow()
        if row < 0:
            return
        name = list(self._mcp_configs.keys())[row]
        reply = QMessageBox.question(
            self, "🔌 Remove MCP Server",
            f"Remove '{name}'?\n\nYou can always re-add it later.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            del self._mcp_configs[name]
            self._refresh_mcp_list()

    # -- Value extraction ---------------------------------------------------

    def _get_value(self, fm: FieldMeta) -> Any:
        """Extract the current value from a widget."""
        w = self._widgets[fm.key]

        if fm.field_type == "bool":
            return w.isChecked()

        if fm.field_type == "int" and fm.nullable:
            if hasattr(w, '_check') and not w._check.isChecked():
                return None
            return w._spin.value()

        if fm.field_type == "int":
            return w.value()

        if fm.field_type == "float":
            return round(w.value(), 3)

        if fm.field_type in ("choice", "device"):
            val = w.currentData()
            # For sample_rate, convert back to int; a value that names no
            # number is one the field does not list, and goes back as read.
            if fm.key == "sample_rate":
                try:
                    return int(float(val))
                except (TypeError, ValueError):
                    return val
            return val if val != "" else None

        if fm.field_type in ("list", "map"):
            list_w = w._list_widget
            rows = [list_w.item(i).text() for i in range(list_w.count())]
            return _rows_to_map(rows) if fm.field_type == "map" else rows

        # str
        text = w.text().strip()
        if fm.nullable and text == "":
            return None
        return text

    # -- Actions ------------------------------------------------------------

    def _on_save(self) -> None:
        """Collect values from widgets and save to config.json."""
        # Start from existing config (preserves keys we don't show in UI)
        config = dict(self._current_config)

        for fm in FIELD_METADATA:
            val = self._get_value(fm)
            default_val = self._defaults.get(fm.key)

            # Only write non-default values to keep config.json clean.
            if _is_default_value(val, default_val):
                config.pop(fm.key, None)
            else:
                config[fm.key] = val

        # Save MCP configs (empty dict = no MCPs, omit from config)
        if self._mcp_configs:
            config["mcps"] = dict(self._mcp_configs)
        else:
            config.pop("mcps", None)

        if _save_json(self._config_path, config):
            debug_log("settings saved to config.json", "settings")
            QMessageBox.information(
                self, "✅ Saved",
                "Settings saved. Restart Jarvis for changes to take effect."
            )
            self.accept()
        else:
            QMessageBox.warning(
                self, "⚠️ Error",
                f"Could not save settings to:\n{self._config_path}"
            )

    def _on_reset(self) -> None:
        """Reset all fields to defaults."""
        reply = QMessageBox.question(
            self, "↩️ Reset to Defaults",
            "Reset all settings to their default values?\n\n"
            "This will overwrite your config.json.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._merged = dict(self._defaults)
        self._current_config = {}

        # Refresh all widgets
        for fm in FIELD_METADATA:
            self._set_widget_value(fm, self._defaults.get(fm.key))

        # Clear MCP configs
        self._mcp_configs = {}
        self._refresh_mcp_list()

        debug_log("settings reset to defaults", "settings")

    def _set_widget_value(self, fm: FieldMeta, value: Any) -> None:
        """Set a widget's value from a config value."""
        w = self._widgets.get(fm.key)
        if w is None:
            return

        if fm.field_type == "bool":
            w.setChecked(bool(value))

        elif fm.field_type == "int" and fm.nullable:
            has_val = value is not None
            w._check.setChecked(has_val)
            w._spin.setEnabled(has_val)
            try:
                w._spin.setValue(int(value) if has_val else 0)
            except (TypeError, ValueError):
                w._spin.setValue(0)

        elif fm.field_type == "int":
            try:
                w.setValue(int(value) if value is not None else 0)
            except (TypeError, ValueError):
                w.setValue(0)

        elif fm.field_type == "float":
            try:
                w.setValue(float(value) if value is not None else 0.0)
            except (TypeError, ValueError):
                w.setValue(0.0)

        elif fm.field_type == "choice":
            _select_choice(w, fm.key, value)

        elif fm.field_type == "device":
            _select_device(w, fm.key, value)

        elif fm.field_type in ("list", "map"):
            list_w = w._list_widget
            list_w.clear()
            for row in _rows_for(fm, value):
                list_w.addItem(row)

        else:  # str
            w.setText(str(value) if value not in (None, "") else "")


# ---------------------------------------------------------------------------
# MCP dialogue windows
# ---------------------------------------------------------------------------

class _MCPCatalogueDialog(QDialog):
    """Dialog for picking MCP servers from the curated catalogue."""

    def __init__(self, existing: Dict[str, Dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("📦 MCP Server Catalogue")
        self.setMinimumSize(480, 420)
        apply_theme(self)

        self._existing = existing
        self._checkboxes: Dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        desc = QLabel("Select MCP servers to add. Already-configured servers are shown as checked.")
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        layout.addWidget(desc)

        # Node.js availability warning
        node_warning = QLabel(
            "⚠️  <b>Node.js not found.</b> Most MCP servers require Node.js. "
            "<a href='https://nodejs.org/' style='color: #f59e0b;'>Download Node.js</a> "
            "and restart Jarvis to use them."
        )
        node_warning.setOpenExternalLinks(True)
        node_warning.setWordWrap(True)
        node_warning.setStyleSheet(
            "background: rgba(239, 68, 68, 0.12);"
            "border: 1px solid rgba(239, 68, 68, 0.35);"
            "border-radius: 8px; padding: 10px 14px; color: #fca5a5; font-size: 12px;"
        )
        node_warning.setVisible(not self._is_node_available())
        layout.addWidget(node_warning)

        # Scrollable list of catalogue entries
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setSpacing(8)

        for entry in CATALOGUE:
            card = QFrame()
            card.setObjectName("card")
            card_layout = QHBoxLayout(card)
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(12)

            cb = QCheckBox()
            already_added = entry.name in existing
            cb.setChecked(already_added)
            if already_added:
                cb.setEnabled(False)
                cb.setToolTip("Already configured")
            self._checkboxes[entry.name] = cb
            card_layout.addWidget(cb)

            text_layout = QVBoxLayout()
            text_layout.setSpacing(2)

            name_label = QLabel(entry.display_name)
            name_label.setStyleSheet("font-weight: bold; font-size: 14px;")
            text_layout.addWidget(name_label)

            desc_label = QLabel(entry.description)
            desc_label.setWordWrap(True)
            desc_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
            text_layout.addWidget(desc_label)

            if entry.needs_api_key:
                key_label = QLabel(f"🔑 Requires {entry.api_key_env_var}")
                key_label.setStyleSheet("color: #fbbf24; font-size: 11px;")
                text_layout.addWidget(key_label)

            card_layout.addLayout(text_layout, 1)
            inner_layout.addWidget(card)

        inner_layout.addStretch()
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        add_btn = QPushButton("🔌 Add Selected")
        add_btn.setObjectName("primary")
        add_btn.clicked.connect(self._on_add)
        btn_layout.addWidget(add_btn)
        layout.addLayout(btn_layout)

    def _on_add(self) -> None:
        """Prompt for API keys if needed, then accept."""
        self._collected_env: Dict[str, Dict[str, str]] = {}
        for entry in self._selected_new_entries():
            if entry.needs_api_key and entry.api_key_env_var:
                key, ok = QInputDialog.getText(
                    self,
                    f"🔑 {entry.display_name} API Key",
                    f"Enter your {entry.api_key_env_var}:\n"
                    f"({entry.api_key_hint or ''})",
                )
                if ok and key.strip():
                    self._collected_env[entry.name] = {entry.api_key_env_var: key.strip()}
                else:
                    # User cancelled key entry — skip this entry
                    self._checkboxes[entry.name].setChecked(False)
                    continue
        self.accept()

    @staticmethod
    def _is_node_available() -> bool:
        """Check if Node.js (npx) is available on the system."""
        try:
            from jarvis.tools.external.mcp_client import _resolve_command
            _resolve_command("npx")
            return True
        except (FileNotFoundError, Exception):
            return False

    def _selected_new_entries(self) -> List[MCPEntry]:
        """Return catalogue entries the user selected (excluding already-configured)."""
        result = []
        for name, cb in self._checkboxes.items():
            if cb.isChecked() and cb.isEnabled():
                result.append(CATALOGUE_BY_NAME[name])
        return result

    def selected_entries_with_env(self) -> List[tuple]:
        """Return list of (MCPEntry, extra_env_dict) for each selected entry."""
        collected = getattr(self, "_collected_env", {})
        return [
            (entry, collected.get(entry.name, {}))
            for entry in self._selected_new_entries()
        ]


class _MCPEditDialog(QDialog):
    """Dialog for adding or editing a single MCP server configuration."""

    def __init__(self, name: str = "", config: Optional[Dict] = None, parent=None):
        super().__init__(parent)
        self._is_edit = bool(name)
        self.setWindowTitle("✏️ Edit MCP Server" if self._is_edit else "🔌 Add Custom MCP Server")
        self.setMinimumSize(440, 340)
        apply_theme(self)

        config = config or {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._name_edit = QLineEdit(name)
        self._name_edit.setPlaceholderText("e.g. filesystem, my-server")
        if self._is_edit:
            self._name_edit.setEnabled(False)
        form.addRow("Name", self._name_edit)

        self._command_edit = QLineEdit(str(config.get("command", "")))
        self._command_edit.setPlaceholderText("e.g. npx, node, python")
        form.addRow("Command", self._command_edit)

        self._args_edit = QLineEdit(" ".join(str(a) for a in config.get("args", [])))
        self._args_edit.setPlaceholderText("e.g. -y @modelcontextprotocol/server-filesystem ~")
        self._args_edit.setToolTip("Space-separated arguments")
        form.addRow("Args", self._args_edit)

        env = config.get("env") or {}
        env_str = " ".join(f"{k}={v}" for k, v in env.items())
        self._env_edit = QLineEdit(env_str)
        self._env_edit.setPlaceholderText("e.g. API_KEY=abc123 (space-separated KEY=VALUE)")
        form.addRow("Env vars", self._env_edit)

        layout.addLayout(form)
        layout.addStretch()

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        save_btn = QPushButton("💾 Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

    def _on_save(self) -> None:
        name = self._name_edit.text().strip()
        command = self._command_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "⚠️ Missing Name", "Please enter a server name.")
            return
        if not command:
            QMessageBox.warning(self, "⚠️ Missing Command", "Please enter a command.")
            return
        self.accept()

    def get_result(self) -> tuple:
        """Return (name, config_dict) from the dialog fields."""
        name = self._name_edit.text().strip()
        command = self._command_edit.text().strip()
        args_text = self._args_edit.text().strip()
        args = args_text.split() if args_text else []
        env_text = self._env_edit.text().strip()
        env = {}
        if env_text:
            for pair in env_text.split():
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    env[k] = v

        cfg = {"transport": "stdio", "command": command, "args": args}
        if env:
            cfg["env"] = env
        return name, cfg
