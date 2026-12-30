"""Opus in, Opus out, and where an utterance ends.

PyAV does the coding. It comes with faster-whisper, which decodes audio files
with it, so a satellite adds no codec library to install.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
from typing import Any, Iterator, List, Optional

import numpy as np

from ..debug import debug_log
from .protocol import DOWNLINK_RATE, FRAME_MS

# What Whisper and the voice detector read.
HEARING_RATE = 16000
# Voiced sound that opens an utterance. A cough or a key press is shorter.
_ONSET_MS = 120

_EMPTY = np.zeros(0, dtype=np.int16)


def _samples(frames: List[Any]) -> np.ndarray:
    parts = [np.asarray(f.to_ndarray()).reshape(-1) for f in frames]
    return np.concatenate(parts).astype(np.int16, copy=False) if parts else _EMPTY


class OpusDecoder:
    """The device's packets as 16 kHz mono samples."""

    def __init__(self) -> None:
        import av

        self._packet = av.Packet
        self._decoder = av.CodecContext.create("libopus", "r")
        self._decoder.layout = "mono"
        self._decoder.open()
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=HEARING_RATE)

    def decode(self, opus: bytes) -> np.ndarray:
        """The samples of one packet. A packet that is not Opus raises."""
        out: List[Any] = []
        for frame in self._decoder.decode(self._packet(opus)):
            out.extend(self._resampler.resample(frame))
        return _samples(out)


class OpusEncoder:
    """Speech at any rate as 60 ms packets at the rate the device plays."""

    def __init__(self) -> None:
        import av

        self._frame = av.AudioFrame
        self._resampler_type = av.AudioResampler
        self._encoder = av.CodecContext.create("libopus", "w")
        self._encoder.sample_rate = DOWNLINK_RATE
        self._encoder.layout = "mono"
        self._encoder.format = "s16"
        self._encoder.bit_rate = 32000
        self._encoder.time_base = Fraction(1, DOWNLINK_RATE)
        self._encoder.options = {"frame_duration": str(FRAME_MS), "application": "voip"}
        self._encoder.open()
        self._size = DOWNLINK_RATE * FRAME_MS // 1000
        self._pending = _EMPTY
        self._written = 0

    def _to_device_rate(self, pcm: np.ndarray, rate: int) -> np.ndarray:
        if rate == DOWNLINK_RATE or not len(pcm):
            return pcm
        resampler = self._resampler_type(format="s16", layout="mono", rate=DOWNLINK_RATE)
        frame = self._frame.from_ndarray(pcm[None, :], format="s16", layout="mono")
        frame.sample_rate = rate
        return _samples(resampler.resample(frame) + resampler.resample(None))

    def _encode(self, block: np.ndarray) -> List[bytes]:
        frame = self._frame.from_ndarray(block[None, :], format="s16", layout="mono")
        frame.sample_rate = DOWNLINK_RATE
        frame.pts = self._written
        self._written += len(block)
        return [bytes(packet) for packet in self._encoder.encode(frame)]

    def feed(self, pcm: np.ndarray, rate: int) -> Iterator[bytes]:
        """The whole packets ``pcm`` completes; the rest waits for more."""
        pcm = self._to_device_rate(np.ascontiguousarray(pcm, dtype=np.int16), rate)
        self._pending = np.concatenate([self._pending, pcm])
        while len(self._pending) >= self._size:
            block, self._pending = self._pending[:self._size], self._pending[self._size:]
            yield from self._encode(np.ascontiguousarray(block))

    def finish(self) -> Iterator[bytes]:
        """What is left, completed with silence so the last word is whole."""
        if len(self._pending):
            block = np.zeros(self._size, dtype=np.int16)
            block[:len(self._pending)] = self._pending
            self._pending = _EMPTY
            yield from self._encode(block)


class SileroDetector:
    """The neural detector faster-whisper carries, fed as the sound arrives.

    A robot's microphone hisses, and next to a fan it hears the fan. WebRTC's
    detector takes such a steady noise for a voice that never stops, and she
    would wait on it; this one does not. Its two networks are shared by the
    process, its memory of the last moments is this conversation's.
    """

    samples = 512
    _CONTEXT = 64
    # A voice opens above the first and holds down to the second, so a soft
    # syllable does not read as silence.
    _OPENS, _HOLDS = 0.5, 0.35

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        model = get_vad_model()
        self._encode = model.encoder_session.run
        self._decode = model.decoder_session.run
        self.reset()
        self(np.zeros(self.samples, dtype=np.int16))
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self._CONTEXT, dtype=np.float32)
        self._voice = False

    def __call__(self, frame: np.ndarray) -> bool:
        sound = frame.astype(np.float32) / 32768.0
        window = np.concatenate([self._context, sound])[None, :]
        self._context = sound[-self._CONTEXT:]
        features = self._encode(None, {"input": window})[0].reshape(1, 128)
        likely, self._state = self._decode(None, {"input": features, "state": self._state})
        self._voice = float(np.ravel(likely)[0]) >= (self._HOLDS if self._voice else self._OPENS)
        return self._voice


class WebRtcDetector:
    """The detector of the computer's microphone, when Silero cannot load."""

    samples = HEARING_RATE * 20 // 1000

    def __init__(self, aggressiveness: int) -> None:
        import webrtcvad

        self._vad = webrtcvad.Vad(min(max(int(aggressiveness), 0), 3))

    def reset(self) -> None:
        pass

    def __call__(self, frame: np.ndarray) -> bool:
        return self._vad.is_speech(frame.tobytes(), HEARING_RATE)


def voice_detector(aggressiveness: int) -> Any:
    try:
        return SileroDetector()
    except Exception as e:
        debug_log(f"satellite: Silero not loaded, using WebRTC's detector: {e!r}", "satellite")
        return WebRtcDetector(aggressiveness)


class Utterance:
    """Collects what is said until the speaker stops.

    ``feed`` returns the whole utterance the moment it ends, None before.
    ``detector`` says of each ``detector.samples`` samples whether they are a
    voice.
    """

    def __init__(self, detector: Any, *, silence_ms: int, pre_roll_ms: int,
                 longest_ms: int) -> None:
        self._detector = detector
        frame_ms = detector.samples * 1000 / HEARING_RATE

        def frames(ms: float) -> int:
            return max(1, round(ms / frame_ms))

        self._silence = frames(silence_ms)
        self._onset = frames(_ONSET_MS)
        self._longest = frames(longest_ms)
        self._before: deque = deque(maxlen=frames(pre_roll_ms) + self._onset)
        self.reset()

    def reset(self) -> None:
        self._rest = _EMPTY
        self._before.clear()
        self._kept: List[np.ndarray] = []
        self._voiced = 0
        self._quiet = 0
        self._detector.reset()

    @property
    def speaking(self) -> bool:
        return bool(self._kept)

    def feed(self, pcm: np.ndarray) -> Optional[np.ndarray]:
        size = self._detector.samples
        self._rest = np.concatenate([self._rest, pcm])
        while len(self._rest) >= size:
            frame, self._rest = self._rest[:size], self._rest[size:]
            if self._take(frame):
                return self.take()
        return None

    def _take(self, frame: np.ndarray) -> bool:
        voiced = self._detector(frame)
        if not self._kept:
            self._before.append(frame)
            self._voiced = self._voiced + 1 if voiced else 0
            if self._voiced >= self._onset:
                self._kept = list(self._before)
                self._quiet = 0
            return False
        self._kept.append(frame)
        self._quiet = 0 if voiced else self._quiet + 1
        return self._quiet >= self._silence or len(self._kept) >= self._longest

    def take(self) -> Optional[np.ndarray]:
        """What was collected so far, and start again. None when nobody spoke."""
        said = np.concatenate(self._kept) if self._kept else None
        self.reset()
        return said
