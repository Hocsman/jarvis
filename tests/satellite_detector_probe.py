"""What the satellites' voice detector makes of a voice, and of noise.

Run by ``test_satellite.py`` as a program of its own, because the detector
needs onnxruntime and the suite's process refuses it (``native_guard.py``).
Prints one line of JSON.
"""

import json

import numpy as np

from jarvis.satellite.audio import HEARING_RATE, SileroDetector, Utterance


def _voice(seconds: float) -> np.ndarray:
    """Something a voice detector takes for a voice: a glottal buzz through
    the resonances of vowels, a syllable every fifth of a second."""
    rate, out = HEARING_RATE, []
    vowels = [(700, 1200, 2600), (300, 2300, 3000), (400, 800, 2600), (550, 1800, 2500)]
    for i in range(round(seconds / 0.2)):
        n = int(rate * 0.2)
        t = np.arange(n) / rate
        pitch = 120 + 15 * np.sin(2 * np.pi * 2 * (t + i * 0.2))
        phase = 2 * np.pi * np.cumsum(pitch) / rate
        sound = np.zeros(n)
        for harmonic in range(1, 30):
            hertz = 120 * harmonic
            gain = sum(np.exp(-((hertz - f) / 130) ** 2) for f in vowels[i % len(vowels)])
            sound += (gain + 0.02) / harmonic ** 0.3 * np.sin(harmonic * phase)
        out.append(sound * np.sin(np.pi * np.arange(n) / n) ** 0.5)
    sound = np.concatenate(out)
    return (sound / np.abs(sound).max() * 9000).astype(np.int16)


def _utterance() -> Utterance:
    return Utterance(SileroDetector(), silence_ms=800, pre_roll_ms=240, longest_ms=12000)


def _heard_over(hiss: float):
    """Seconds of the utterance found in two seconds of voice, or None."""
    quiet = np.zeros(2 * HEARING_RATE, dtype=np.int16)
    sound = np.concatenate([quiet[:HEARING_RATE], _voice(2.0), quiet])
    sound = (sound + np.random.default_rng(1).normal(0, hiss, len(sound))).astype(np.int16)
    said = _utterance().feed(sound)
    return None if said is None else len(said) / HEARING_RATE


def _noise_opens_an_utterance() -> bool:
    utterance = _utterance()
    utterance.feed(np.random.default_rng(1).normal(0, 600, 5 * HEARING_RATE).astype(np.int16))
    return utterance.speaking


if __name__ == "__main__":
    print(json.dumps({
        "voice": {str(hiss): _heard_over(hiss) for hiss in (0, 40, 300)},
        "noise_opens_an_utterance": _noise_opens_an_utterance(),
    }))
