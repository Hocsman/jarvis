"""What a satellite borrows from her: ears, answer and voice."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ..debug import debug_log
from ..listening.whisper_vad import transcribe
from .session import Brain, Heard, NotReady


class SharedEars:
    """Whisper, as the listener loaded it.

    One model in memory for the microphone, the dictation and the satellites,
    and one lock, since it reads one recording at a time.
    """

    def __init__(self, listener: Any, cfg: Any) -> None:
        self._listener = listener
        self._language = getattr(cfg, "whisper_language", None)
        self._vad = bool(getattr(cfg, "whisper_vad", True))
        self._no_speech = float(getattr(cfg, "whisper_no_speech_threshold", 0.5))

    def __call__(self, samples: np.ndarray) -> Heard:
        audio = samples.astype(np.float32) / 32768.0
        mlx = getattr(self._listener, "_whisper_backend", None) == "mlx"
        if not mlx and getattr(self._listener, "model", None) is None:
            if not self._listener.is_alive():
                # It has ended and said why. Nothing will load it now.
                raise RuntimeError("Whisper is not loaded, and the listener has stopped")
            raise NotReady("Je n'ai pas fini de démarrer.")
        with self._listener.transcribe_lock:
            segments, language = self._read_mlx(audio) if mlx else self._read(audio)
        # Whisper writes sentences out of silence and says so in this number.
        words = " ".join(
            text.strip() for text, no_speech in segments if no_speech < self._no_speech)
        debug_log(f"satellite: heard {len(words)} chars ({language})", "satellite")
        return Heard(words.strip(), language)

    def _read(self, audio: np.ndarray):
        segments, info = transcribe(
            self._listener.model, audio, language=self._language, voice_detector=self._vad)
        return ([(s.text, getattr(s, "no_speech_prob", 0.0)) for s in segments],
                getattr(info, "language", None) or self._language)

    def _read_mlx(self, audio: np.ndarray):
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=self._listener._mlx_model_repo, language=self._language)
        return ([(s.get("text", ""), s.get("no_speech_prob", 0.0))
                 for s in result.get("segments", [])],
                result.get("language") or self._language)


def build_brain(cfg: Any, listener: Any, voice: Any,
                answer: Callable[..., Optional[str]]) -> Brain:
    """``voice`` is a Piper engine, the one whose speech comes as samples
    whether or not anything plays on the computer."""
    return Brain(hear=SharedEars(listener, cfg), answer=answer, render=voice.render)
