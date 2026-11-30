"""Echo detection and suppression logic for preventing TTS feedback."""

import time
from typing import Optional, List
import re

from ..debug import debug_log
from .room_floor import FALLBACK_FLOOR

from rapidfuzz import fuzz


class EchoDetector:
    """Handles echo detection to prevent TTS feedback loops."""

    # A hot-window transcript scoring at or above this against the last
    # thing spoken is her own voice coming back, and is dropped before
    # the intent judge sees it. Named because it is a contract with
    # anything Yuba says: a reply whose wording pushes a likely answer
    # over this line silently deletes that answer.
    PURE_ECHO_THRESHOLD: int = 70

    def __init__(self, echo_tolerance: float = 0.3, energy_spike_threshold: float = 2.0):
        """
        Initialize echo detector.
        
        Args:
            echo_tolerance: Time window after TTS for echo detection (seconds)
            energy_spike_threshold: Energy multiplier to distinguish real input from echo
        """
        self.echo_tolerance = echo_tolerance
        self.energy_spike_threshold = energy_spike_threshold
        
        # TTS tracking
        self._tts_start_time: float = 0.0
        self._last_tts_finish_time: float = 0.0
        # The quiet her engine played after her last sound before her
        # reply was done (`track_tts_finish`, `last_sound_time`).
        self._last_quiet_tail: float = 0.0
        # Her reply lower-cased, as every fuzzy comparison reads it, and as
        # she said it (`her_reply_as_said`).
        self._last_tts_text: str = ""
        self._last_tts_said: str = ""
        self._tts_energy_baseline: float = 0.0
        self._tts_exact_duration: Optional[float] = None  # Exact audio duration from Piper
        # Acceptance policy — shared threshold for any salvage decision:
        # the minimum word count required both for the overlapped prefix and
        # for the non-echo remainder we keep. 3 is low enough to admit short
        # natural follow-ups ("tell me more please") while high enough to
        # reject Whisper's echo-tail hallucinations ("…regions like Steneti").
        self.min_salvage_words: int = 3
        # How much the half being discarded must resemble what she just
        # said, as a whole-string ratio. Measured band: real echo 57-60,
        # his own words 34-52. Set between them, leaning high because
        # over-cutting destroys and under-cutting only leaves noise.
        self.echo_prefix_threshold: int = 55
        
        # Utterance timing
        self._utterance_start_time: float = 0.0
        self._utterance_end_time: float = 0.0
    
    def track_tts_start(self, tts_text: str, baseline_energy: float = FALLBACK_FLOOR,
                        exact_duration: Optional[float] = None,
                        continues: bool = False, start_delay: float = 0.0) -> None:
        """
        Track when TTS starts speaking.

        Args:
            tts_text: Text being spoken by TTS
            baseline_energy: The room's quiet level as this text is queued:
                what the microphone hears while neither the thinking tune
                nor her voice plays (`room_floor.py`). When the text starts
                a reply it becomes the floor the voice proof weighs
                utterances against (`utterance_carries_a_voice`).
            exact_duration: Exact audio duration in seconds (from Piper synthesis)
            continues: True when this is a later chunk of a reply already
                being spoken. The reference text then accumulates instead
                of being replaced, and the start time and the floor are
                left alone.

                A streamed reply arrives sentence by sentence, and every
                consumer of ``_last_tts_text`` compares what the microphone
                heard against it. Replacing it per chunk would leave an
                echo of the first sentence — reaching the mic while the
                third plays — compared against the third, matching nothing,
                and taken for the user. The reference is the reply, never
                the chunk.

                The start time is not restamped either: echo windows are
                timed from when she began speaking, and pushing that
                forward on each chunk would let a late echo look like
                fresh speech.

                Nor is the floor taken again: a reply is weighed against
                one floor, the room's as it began. A later chunk is queued
                while she speaks, when the room has been heard at most in
                the gaps between her sentences.
            start_delay: How much later than usual her voice will be heard
                (a talking face holds it back by its delay). Her words are
                timed from that much later.
        """
        duration_info = f", exact_duration={exact_duration:.2f}s" if exact_duration else ""
        if continues and self._last_tts_text:
            self._last_tts_text = (
                self._last_tts_text + " " + tts_text.lower().strip()).strip()
            self._last_tts_said = (self._last_tts_said + " " + tts_text.strip()).strip()
            debug_log(f"TTS continues the reply, text_len={len(tts_text)}, floor kept at "
                      f"{self._tts_energy_baseline:.4f} from its first sentence "
                      f"(room now {baseline_energy:.4f}){duration_info}", "echo")
        else:
            self._tts_start_time = time.time() + start_delay
            self._last_tts_text = tts_text.lower().strip()
            self._last_tts_said = tts_text.strip()
            self._tts_energy_baseline = baseline_energy
            debug_log(f"TTS started, text_len={len(tts_text)}, "
                      f"floor={baseline_energy:.4f}{duration_info}", "echo")
        self._tts_exact_duration = exact_duration
    
    def utterance_carries_a_voice(self, utterance_energy: float) -> bool:
        """True when the utterance has someone's voice on top of the echo.

        Text cannot tell a hallucination from a barge-in: Whisper turned
        background noise into "Thank you." while she was speaking French,
        and "are there words here she did not say?" answered yes, because
        there were. She replied to it.

        What separates them is that one of them moved air. A person
        talking over her puts their voice on top of the echo and the level
        rises above the room's quiet level recorded when she started
        speaking; noise dreamt into words does not.

        Reuses `energy_spike_threshold`, the multiplier the detector
        already applies to this same question in the post-TTS cooldown,
        rather than inventing a second number for the same physics.

        Fails open twice over. With no baseline there is nothing to
        compare against, and an energy of zero is the listener's "not
        measured" value rather than a claim of silence — treating either
        as noise would eat real speech.
        """
        if self._tts_energy_baseline <= 0 or utterance_energy <= 0:
            return True
        return utterance_energy > self._tts_energy_baseline * self.energy_spike_threshold

    @property
    def her_reply_as_said(self) -> str:
        """Her last reply as she said it, its case kept, a streamed reply's
        sentences joined: what the word proofs read, since the parts of a
        compound name she says ("archivePhotos") are found from its case
        (`her_words_and_name_parts`)."""
        return self._last_tts_said

    @property
    def last_sound_time(self) -> float:
        """When her last sound ended, 0 before she has spoken: her reply's
        end less the quiet her engine reported playing after it."""
        if self._last_tts_finish_time <= 0:
            return 0.0
        return self._last_tts_finish_time - self._last_quiet_tail

    def track_tts_finish(self, *, quiet_tail: float) -> None:
        """Track when her reply finished playing, and when its last sound
        ended: *quiet_tail* seconds before, the quiet her engine reported
        playing after it (`quiet_tail` on each engine), 0 when it cannot
        tell."""
        self._last_quiet_tail = max(0.0, quiet_tail)
        self._last_tts_finish_time = time.time()
        debug_log(f"TTS finished, her last sound {self._last_quiet_tail:.2f}s before", "echo")
    
    def track_utterance_timing(self, start_time: float, end_time: float) -> None:
        """
        Track timing of user utterance.
        
        Args:
            start_time: When user started speaking
            end_time: When user finished speaking
        """
        self._utterance_start_time = start_time
        self._utterance_end_time = end_time
    
    def _normalize_for_comparison(self, text: str) -> str:
        """
        Normalize text for echo comparison.

        Handles differences between TTS text and how Whisper transcribes it:
        - Degree symbols: 9°C → 9 degrees celsius
        - Common TTS pronunciation variations
        """
        normalized = text.lower().strip()

        # Normalize degree symbols - TTS says "9 degrees celsius" for "9°C"
        # Handle patterns like "9°c", "9°C", "9° C", etc.
        normalized = re.sub(r'(\d+)\s*°\s*c\b', r'\1 degrees celsius', normalized)
        normalized = re.sub(r'(\d+)\s*°\s*f\b', r'\1 degrees fahrenheit', normalized)
        normalized = re.sub(r'(\d+)\s*°', r'\1 degrees', normalized)  # Generic degree

        # Remove parentheses (TTS often reads "48°F (9°C)" as separate parts)
        normalized = re.sub(r'\(([^)]+)\)', r'\1', normalized)

        return normalized

    def _check_text_similarity(self, heard_text: str, tts_text: str, threshold: int = 85) -> bool:
        """
        Check if heard text is similar to TTS text using fuzzy matching.

        Args:
            heard_text: Text heard from audio
            tts_text: Text that was spoken by TTS
            threshold: Similarity threshold (0-100). Higher = stricter matching.
                      Use 85 for normal mode, 92 for hot window mode.

        Returns:
            True if texts are similar (likely echo)
        """
        if not heard_text or not tts_text:
            return False

        # Normalize both texts to handle TTS/Whisper differences
        heard_lower = self._normalize_for_comparison(heard_text)
        tts_lower = self._normalize_for_comparison(tts_text)

        # Use rapidfuzz for robust matching.
        # partial_ratio is excellent for finding echoes which are often substrings.
        # token_set_ratio is good at handling ASR errors where some words might be wrong.
        partial_score = fuzz.partial_ratio(heard_lower, tts_lower)
        token_set_score = fuzz.token_set_ratio(heard_lower, tts_lower)

        # We take the higher of the two scores.
        best_score = max(partial_score, token_set_score)

        is_similar = best_score >= threshold

        if is_similar:
            debug_log(f"text similarity match: score={best_score:.1f} (threshold={threshold}), heard='{heard_lower}', tts='{tts_lower[:100]}...'", "echo")

        return is_similar
    
    def _matches_tts_segment(self, heard_text: str, tts_rate: float, utterance_start_time: float) -> bool:
        """Checks if heard text matches the likely TTS segment playing at a given time.

        Uses two-phase approach:
        1. First check time-based segment (handles typical cases)
        2. If no match, search forward with extended window (handles TTS timing drift)

        TTS timing can drift significantly from calculated position due to:
        - Variable speech rate (pauses, emphasis)
        - System TTS buffering delays
        - Audio processing latency
        """
        if not (self._tts_start_time > 0 and utterance_start_time > 0):
            return False

        time_offset = utterance_start_time - self._tts_start_time
        time_offset_with_tolerance = max(0, time_offset - self.echo_tolerance)

        tts_words = self._last_tts_text.split()

        if not tts_words:
            return False

        # Use exact duration from Piper if available, otherwise estimate from WPM
        if self._tts_exact_duration and self._tts_exact_duration > 0:
            words_per_sec = len(tts_words) / self._tts_exact_duration
        else:
            words_per_sec = tts_rate / 60.0

        estimated_word_index = int(time_offset_with_tolerance * words_per_sec)

        # The window for checking the echo must be large enough to account for transcription errors
        # and the length of the heard text itself.
        heard_word_count = len(heard_text.split())
        # Use round() instead of int() for better accuracy and add a base tolerance.
        tolerance_words = round(self.echo_tolerance * words_per_sec) + 5

        start_idx = max(0, estimated_word_index - tolerance_words)
        # The end of the window should be far enough out to contain all the words we heard.
        end_idx = min(len(tts_words), estimated_word_index + heard_word_count + tolerance_words)

        # Phase 1: Check precise time-based segment
        relevant_tts_text = " ".join(tts_words[start_idx:end_idx])
        if relevant_tts_text:
            debug_log(f"checking TTS portion: time_offset={time_offset:.2f}s, '{relevant_tts_text[:50]}...'", "echo")
            if self._check_text_similarity(heard_text, relevant_tts_text):
                return True

        # Phase 2: Search forward for TTS timing drift
        # TTS often runs ahead of calculated position due to variable speech rate and buffering
        # Extend search forward by up to 8 seconds worth of text (conservative to avoid false positives)
        drift_seconds = 8.0
        drift_words = int(drift_seconds * words_per_sec)
        extended_start = end_idx  # Start where phase 1 ended
        extended_end = min(len(tts_words), end_idx + drift_words)

        if extended_end > extended_start:
            extended_segment = " ".join(tts_words[extended_start:extended_end])
            if extended_segment:
                debug_log(f"checking extended TTS portion (drift +{extended_end - extended_start} words): '{extended_segment[:50]}...'", "echo")
                # Use higher threshold (90) to reduce false positives in extended search
                if self._check_text_similarity(heard_text, extended_segment, threshold=90):
                    debug_log(f"matched in extended search (TTS timing drift)", "echo")
                    return True

        return False

    def cleanup_leading_echo_during_tts(self, heard_text: str, tts_rate: float, utterance_start_time: float) -> str:
        """Remove leading overlap against the TTS text to salvage user suffix during TTS.

        If the user starts speaking while TTS is active and their transcript begins with
        TTS content, trim that content and return the remainder so we can accept it.

        This uses a two-phase approach:
        1. First try a timing-based segment (fast, handles typical cases)
        2. If that fails, search the full TTS text (handles timing mismatches)
        """
        if not heard_text or not self._last_tts_text or not (self._tts_start_time > 0 and utterance_start_time > 0):
            return heard_text

        tts_words = self._last_tts_text.lower().strip().split()
        heard_words = heard_text.lower().strip().split()

        if not tts_words or not heard_words:
            return heard_text

        # Normalize tokens to ignore punctuation and curly quotes while comparing
        def _clean_token(token: str) -> str:
            t = token.replace("'", "'")
            # drop all non-alphanumeric except apostrophe
            return re.sub(r"[^a-z0-9']+", "", t)

        tts_clean = [_clean_token(w) for w in tts_words]
        heard_clean = [_clean_token(w) for w in heard_words]

        # Phase 1: Try timing-based segment first (faster for typical cases)
        time_offset = utterance_start_time - self._tts_start_time
        time_offset_with_tolerance = max(0, time_offset - self.echo_tolerance)
        # Use exact duration from Piper if available, otherwise estimate from WPM
        if self._tts_exact_duration and self._tts_exact_duration > 0:
            words_per_sec = len(tts_words) / self._tts_exact_duration
        else:
            words_per_sec = tts_rate / 60.0
        estimated_word_index = int(time_offset_with_tolerance * words_per_sec)
        tolerance_words = round(self.echo_tolerance * words_per_sec) + 5
        start_idx = max(0, estimated_word_index - tolerance_words)
        end_idx = min(len(tts_words), estimated_word_index + len(heard_words) + tolerance_words)
        segment_clean = tts_clean[start_idx:end_idx]

        max_overlap = 0
        if segment_clean:
            limit = min(len(segment_clean), len(heard_clean))
            for i in range(limit, 0, -1):
                if segment_clean[-i:] == heard_clean[:i]:
                    max_overlap = i
                    break

        # Phase 2: Search full TTS text for better match
        # Always try to find the longest overlap at TTS end, not just timing-based segment
        # This handles timing drift and finds cases where entire heard text is TTS
        limit = min(len(tts_clean), len(heard_clean))
        for i in range(limit, max(max_overlap, self.min_salvage_words - 1), -1):
            if tts_clean[-i:] == heard_clean[:i]:
                if i > max_overlap:
                    debug_log(f"salvage: found longer match at TTS end ({i} vs {max_overlap} words)", "echo")
                    max_overlap = i
                break

        if 0 < max_overlap < len(heard_words) and max_overlap >= self.min_salvage_words:
            cleaned_text = " ".join(heard_words[max_overlap:])
            overlap_text = " ".join(heard_words[:max_overlap])
            debug_log(f"cleaned leading echo during TTS. Overlap: '{overlap_text}'. Cleaned: '{cleaned_text}'", "echo")
            return cleaned_text

        # Phase 3: Fuzzy matching fallback for transcription differences
        # When exact word matching fails (e.g., "cuppa" vs "cup"), try fuzzy matching
        # on prefixes of heard text against the TTS TAIL (not full TTS)
        if len(heard_words) > self.min_salvage_words:
            # Get the tail of TTS (last ~50% of words) - this is what would be echoed
            # when mic picks up the end of TTS playback
            tts_words_list = self._last_tts_text.lower().strip().split()
            tts_tail_start = max(0, len(tts_words_list) // 2)
            tts_tail = " ".join(tts_words_list[tts_tail_start:])
            tts_tail_normalized = self._normalize_for_comparison(tts_tail)

            # Try different split points in the heard text
            # Start from around 70% of words (likely some echo) and work down to min overlap
            min_prefix_words = self.min_salvage_words
            max_prefix_words = min(len(heard_words) - 2, int(len(heard_words) * 0.85))

            for prefix_len in range(max_prefix_words, min_prefix_words - 1, -1):
                heard_prefix = " ".join(heard_words[:prefix_len])
                heard_prefix_normalized = self._normalize_for_comparison(heard_prefix)

                # Check if this prefix matches the TTS TAIL using partial_ratio
                # This ensures we're matching the END of TTS (the echo) not middle content
                score = fuzz.partial_ratio(heard_prefix_normalized, tts_tail_normalized)

                if score >= 85:
                    suffix = " ".join(heard_words[prefix_len:])
                    # Make sure suffix is meaningful (not just a word or two)
                    # AND that the suffix doesn't also match TTS (would mean pure echo)
                    if len(suffix.split()) >= 2:
                        suffix_normalized = self._normalize_for_comparison(suffix)
                        suffix_match = fuzz.partial_ratio(suffix_normalized, tts_tail_normalized)
                        # Only salvage if suffix is sufficiently DIFFERENT from TTS
                        if suffix_match < 70:
                            debug_log(
                                f"salvage (fuzzy): prefix_score={score}, suffix_score={suffix_match}, "
                                f"prefix='{heard_prefix[:40]}...', suffix='{suffix}'", "echo"
                            )
                            return suffix

        return heard_text
    
    def salvage_after_echo_tail(self, heard_text: str) -> Optional[str]:
        """Find the rightmost echo-like window in heard and salvage the rest.

        The existing salvage paths (cleanup_leading_echo, the fuzzy Phase 3
        inside cleanup_leading_echo_during_tts) both have a blind spot for
        the common field pattern where:

          * Whisper mis-transcribes the first echo word (e.g. 'explores' →
            'laws'), breaking exact word-match salvage.
          * The real follow-up is short (1–3 words: "Who made it?"), so the
            fuzzy iteration — which prefers the shortest suffix — truncates
            it by one word ("made it" instead of "who made it").

        This helper scans right-to-left over word boundaries in `heard` and
        asks: does the window of N words ending here look like it came
        from the TTS tail? The rightmost position where that's true marks
        the end of the echo; everything after it is the user's real speech.

        Returns the salvaged tail, or None when the text is pure echo,
        pure non-echo, or too short to reason about.

        Kept separate from the existing salvage helpers rather than merged
        into them so their current behaviour (and callers) don't change —
        this runs as a last-resort salvage when the others return unchanged.
        """
        if not heard_text or not self._last_tts_text:
            return None

        tts_text = self._last_tts_text.lower().strip()
        heard_words_raw = heard_text.strip().split()
        heard_words = [w.lower() for w in heard_words_raw]
        if len(heard_words) < 4:
            # Too short to contain both echo and follow-up.
            return None

        # Look at the tail of TTS — the part most likely to have leaked into
        # the mic. ~20 words is enough to cover the typical phrase-length
        # echoes without picking up mid-response content.
        tts_words = tts_text.split()
        tail_words = tts_words[-20:] if len(tts_words) > 20 else tts_words
        tts_tail = " ".join(tail_words)
        tts_tail_normalized = self._normalize_for_comparison(tts_tail)

        # Window size for the "does this look like echo?" probe. Small enough
        # to find a boundary precisely; large enough that coincidental word
        # overlap (a single shared word like "the") doesn't score high.
        window_size = 5
        echo_threshold = 85  # partial_ratio score that counts as "echo-like"

        # Scan boundaries right-to-left so we find the RIGHTMOST echo
        # window. The salvage is heard_words[boundary:], so a higher
        # boundary strips more — which costs the first word or two of his
        # real speech when the seam sits inside it ("who else is coming"
        # comes back as "else is coming"). Pinned in
        # tests/test_echo_ne_coupe_pas_sa_correction.py rather than
        # changed: an interrogative lost is a shade of meaning the intent
        # judge reads past, and moving which window wins moves every
        # salvage in the system.
        best_boundary: Optional[int] = None
        min_suffix_words = self.min_salvage_words
        # Boundary must leave at least min_suffix_words after it, and have
        # at least window_size words before it to form a meaningful window.
        max_boundary = len(heard_words) - min_suffix_words
        min_boundary = window_size

        for boundary in range(max_boundary, min_boundary - 1, -1):
            window = " ".join(heard_words[boundary - window_size:boundary])
            window_normalized = self._normalize_for_comparison(window)
            score = fuzz.partial_ratio(window_normalized, tts_tail_normalized)
            if score < echo_threshold:
                continue

            suffix_words = heard_words[boundary:]
            # Guard: suffix itself must NOT look like echo, otherwise we're
            # salvaging an echo continuation.
            suffix_normalized = self._normalize_for_comparison(" ".join(suffix_words))
            suffix_score = fuzz.partial_ratio(suffix_normalized, tts_tail_normalized)
            if suffix_score >= 70:
                continue

            # And the half about to be DESTROYED must itself be her voice.
            #
            # Checking only the seam was the whole defect: when he corrects
            # her he necessarily reuses her wording, so a five-word window
            # scoring 85 is found inside his own sentence and everything
            # before it — the correction — is thrown away. Measured, "no my
            # next meeting is at three o'clock can you check again" came
            # back as "can you check again".
            #
            # `ratio` rather than `partial_ratio`, deliberately: the prefix
            # has to be substantially the SAME STRING as her tail, not
            # merely contain a fragment of it. Measured over two replies,
            # real echo prefixes score 57-60 and his own words 34-52, where
            # `partial_ratio` puts them 94-95 against 81-88 and cannot
            # separate them at all.
            prefix_normalized = self._normalize_for_comparison(
                " ".join(heard_words[:boundary])
            )
            if fuzz.ratio(prefix_normalized, tts_tail_normalized) < self.echo_prefix_threshold:
                # Ties lean towards keeping. Leaving her words at the front
                # of his sentence is noise the intent judge reads past;
                # cutting his correction destroys it, and the caller
                # overwrites the transcript buffer, so nothing downstream
                # can recover it.
                continue

            best_boundary = boundary
            break

        if best_boundary is None:
            return None

        # Rebuild the salvage preserving original capitalisation/punctuation.
        salvaged = " ".join(heard_words_raw[best_boundary:]).strip()
        if not salvaged:
            return None
        debug_log(
            f"salvage_after_echo_tail: boundary={best_boundary}, "
            f"salvaged='{salvaged}'",
            "echo",
        )
        return salvaged

    def _salvage_suffix_from_echo(self, heard_text: str, tts_rate: float, utterance_start_time: float) -> Optional[str]:
        """Check if heard text has user speech after a TTS echo prefix.

        This handles the case where the microphone picks up the end of TTS
        followed by user speech. For example:
        - TTS: "...temperature will be around 10°C. A great day to grab a cuppa."
        - Heard: "10 degrees. A great day to grab a cup. Tell me a random topic."
        - Salvaged: "Tell me a random topic."

        Returns:
            Salvaged user speech if found, None otherwise
        """
        if not heard_text or not self._last_tts_text:
            return None

        # Use cleanup_leading_echo_during_tts which already handles this
        salvaged = self.cleanup_leading_echo_during_tts(heard_text, tts_rate, utterance_start_time)

        # If salvage returned something different, there's user speech
        if salvaged and salvaged != heard_text:
            return salvaged

        # Also try the simpler cleanup_leading_echo for cases where timing info isn't helpful
        salvaged = self.cleanup_leading_echo(heard_text)
        if salvaged and salvaged != heard_text:
            return salvaged

        return None

    def cleanup_leading_echo(self, heard_text: str) -> str:
        """Removes leading text from a query if it overlaps with the end of the last TTS."""
        if not heard_text or not self._last_tts_text:
            return heard_text

        # Normalize to handle TTS/Whisper differences (e.g., "5.7°C" vs "5.7 degrees Celsius")
        heard_normalized = self._normalize_for_comparison(heard_text)
        tts_normalized = self._normalize_for_comparison(self._last_tts_text)

        heard_words = heard_normalized.split()
        tts_words = tts_normalized.split()
        original_heard_words = heard_text.lower().strip().split()

        if not heard_words or not tts_words:
            return heard_text

        # Strip punctuation from words for comparison (handles "kensington," vs "kensington")
        def strip_punct(word: str) -> str:
            return re.sub(r"[^\w']", "", word)

        heard_clean = [strip_punct(w) for w in heard_words]
        tts_clean = [strip_punct(w) for w in tts_words]

        def _words_match(a: list, b: list) -> bool:
            """Check if two word lists match, allowing fuzzy per-word comparison."""
            if len(a) != len(b):
                return False
            for wa, wb in zip(a, b):
                if wa == wb:
                    continue
                # Allow fuzzy match for words Whisper may transcribe differently
                # (e.g. "tbilisi" vs "tvalisi")
                if fuzz.ratio(wa, wb) >= 70:
                    continue
                return False
            return True

        max_overlap = 0
        for i in range(min(len(tts_clean), len(heard_clean)), 0, -1):
            if _words_match(tts_clean[-i:], heard_clean[:i]):
                max_overlap = i
                break

        # Only cleanup if there's a remainder and the overlap is at least 2 words.
        if 0 < max_overlap < len(heard_words) and max_overlap >= 2:
            # Use original words for output (preserving capitalization etc.)
            # But we need to map normalized word count to original word count
            # This is approximate - normalized may have different word count
            original_word_count = len(original_heard_words)
            normalized_word_count = len(heard_words)
            if original_word_count == normalized_word_count:
                cleaned_text = " ".join(original_heard_words[max_overlap:])
            else:
                # Word count differs due to normalization - use normalized words
                cleaned_text = " ".join(heard_words[max_overlap:])
            overlap_text = " ".join(heard_words[:max_overlap])
            debug_log(f"cleaned leading echo. Overlap: '{overlap_text}'. Cleaned: '{cleaned_text}'", "echo")
            return cleaned_text

        return heard_text
    
    def should_reject_as_echo(self, heard_text: str, current_energy: float,
                            is_during_tts: bool = False, tts_rate: float = 200.0,
                            utterance_start_time: float = 0.0,
                            in_hot_window: bool = False) -> bool:
        """Main entry point for echo detection decision.

        Args:
            heard_text: Text heard from audio
            current_energy: Current audio energy level
            is_during_tts: Whether TTS is currently playing
            tts_rate: TTS speaking rate in words per minute
            utterance_start_time: When the utterance started
            in_hot_window: Whether we're in hot window mode (use higher threshold)
        """
        if not self._last_tts_text:
            return False

        # Use higher similarity threshold in hot window to reduce false rejections
        # of valid follow-up speech
        similarity_threshold = 92 if in_hot_window else 85

        debug_log(f"echo check: heard='{heard_text[:50]}...', tts_available=True, is_during_tts={is_during_tts}, energy={current_energy:.4f}, hot_window={in_hot_window}", "echo")

        # --- Case 1: During TTS Playback ---
        # Use segment matching first to allow for interruptions like "stop".
        # But also fallback to full-TTS check for long utterances with timing drift.
        if is_during_tts:
            if self._matches_tts_segment(heard_text, tts_rate, utterance_start_time):
                debug_log(f"rejected as echo during TTS (segment match): '{heard_text}'", "echo")
                return True

            # Fallback: For long utterances (>4 words), check against full TTS at lower threshold.
            # This catches echoes with significant timing drift that segment matching misses.
            # Short utterances skip this to avoid false rejections of "stop", "quiet" etc.
            word_count = len(heard_text.split())
            if word_count > 4:
                # Use threshold 70 for during-TTS fallback (same as hot window after-TTS check)
                if self._check_text_similarity(heard_text, self._last_tts_text, threshold=70):
                    # Before rejecting, check if the match is concentrated in a prefix
                    # If there's user speech in the suffix, we should salvage it, not reject
                    salvaged = self._salvage_suffix_from_echo(heard_text, tts_rate, utterance_start_time)
                    if salvaged and salvaged != heard_text:
                        debug_log(f"full-TTS fallback: salvaged suffix '{salvaged}' from mixed echo+speech", "echo")
                        # Don't reject - there's user speech to salvage
                        # The caller should use cleanup_leading_echo_during_tts to get the clean text
                        return False
                    debug_log(f"rejected as echo during TTS (full-TTS fallback, {word_count} words): '{heard_text}'", "echo")
                    return True

            debug_log("NOT echo during TTS - text does not match segment or full TTS.", "echo")
            return False

        # --- Case 2: After TTS Playback ---
        # Decisions are based on when the utterance started.
        if self._last_tts_finish_time > 0 and utterance_start_time > 0:
            time_since_finish = utterance_start_time - self._last_tts_finish_time
            text_matches_full_tts = self._check_text_similarity(heard_text, self._last_tts_text, similarity_threshold)

            # Primary Cooldown Window (e.g., < 0.3s)
            if 0 <= time_since_finish < self.echo_tolerance:
                is_low_energy = current_energy < self._tts_energy_baseline * self.energy_spike_threshold
                if text_matches_full_tts and is_low_energy:
                    debug_log(f"rejected as echo in cooldown (text match + low energy): '{heard_text}'", "echo")
                    return True
                else:
                    debug_log(f"accepted in cooldown (high energy or no text match): '{heard_text}'", "voice")

            # Extended Delayed-Echo Window (e.g., < 1.5s)
            elif self.echo_tolerance <= time_since_finish < 1.5:
                if text_matches_full_tts:
                    debug_log(f"rejected as delayed echo in extended window (text match): '{heard_text}'", "echo")
                    return True

        # --- Default Case ---
        debug_log("NOT echo - outside of all detection windows.", "echo")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Words she did not say
# ─────────────────────────────────────────────────────────────────────────────
#
# Shared by the listener, which weighs what it hears against her reply, and
# by the reader of answers to the question she asks before acting, which
# takes her question back out of what was heard (`tools/confirmation.py`).
# The share of words she did not say, which only the listener weighs, stays
# with it (`_SPEECH_SHARE` in `listener.py`).

# A heard word counts as one she said when it matches any word of her
# reply this closely. Deliberately loose, because ASR mangles echo:
# 'perlet' for 'perplexe' scores 71, 'sahas' for 'saas' 89. Measured on
# the day's real transcripts, the share of words she did not say
# (`_SPEECH_SHARE` in `listener.py`) came out the same whether this sits at
# 70, 80 or 90: the design does not rest on the number. The share reads a
# word of two characters its own way (`_SHORT_WORD` in `listener.py`).
ECHO_WORD_MATCH = 80


def her_word(word: str, her_words: list) -> bool:
    """Whether *word* matches a word of her reply as closely as
    `ECHO_WORD_MATCH` asks."""
    return max((fuzz.ratio(word, s) for s in her_words), default=0) >= ECHO_WORD_MATCH


def her_words_and_name_parts(spoken: str) -> list:
    """The words of *spoken*, lower-cased, with the parts of each compound
    name among them as Whisper writes them heard: split where a lower-case
    letter meets an upper-case one, and at underscores ("archivePhotos":
    "archive", "photos"; "sort_old_scans": "sort", "old", "scans")."""
    return [form for forms in _her_words_in_order(spoken) for form in forms]


def _her_words_in_order(spoken: str) -> list:
    """Each word of *spoken* in her order, as the forms it can be heard in:
    itself lower-cased, then the parts of a compound name, which stand where
    the name stands (`her_words_and_name_parts`)."""
    words = []
    for token in re.findall(r"\w+", spoken or "", re.UNICODE):
        spaced = "".join(
            f" {c}" if i and token[i - 1].islower() and c.isupper() else c
            for i, c in enumerate(token))
        parts = [p.lower() for p in re.split(r"[\s_]+", spaced) if p]
        words.append([token.lower()] + (parts if len(parts) > 1 else []))
    return words


def carries_a_word_she_did_not_say(heard: str, spoken: str) -> bool:
    """True when at least one word of *heard* has no counterpart in her
    reply *spoken*.

    The words-she-did-not-say proof for his answer to the question she
    asked before acting. The share of words she did not say that a barge-in
    over her replies clears was measured where his words are his own; an
    answer is made of its question ("I'm about to empty the recycle bin. Do
    you approve?", "yes, I approve"), so most of its words are hers by
    construction and one word is all of his it may carry.

    With one word deciding, the name of the tool she asks about counts as
    she says it and as Whisper writes it heard (`her_words_and_name_parts`):
    the parts of a compound name are hers, not words of his.

    Fails open: with nothing of hers to compare against, everything is the
    user's.
    """
    return any(not hers for _, hers in _words_marked_hers(heard, spoken))


# Words of her reply Whisper may drop between two it kept when her voice
# comes back ("je m'apprête lancer" for "je m'apprête à lancer"). Her order
# is read with this many of her words missing between two heard ones, and no
# more: his answer picking her words out of her question skips more ("je
# valide" leaves out all she said between "je" and "valides" in "Je m'apprête
# à lancer archivePhotos. Tu valides ?").
ORDER_GAP = 1

# The most words his answer made only of her question's words has ("je
# valide", "I do approve"). Her question coming back loses words, sometimes
# enough to break her order ("je lancer archive photos"), and keeps most of
# them: past this many, words all hers out of her order are her question.
ANSWER_IN_HER_WORDS = 3

# Sentence-ish boundaries in what Whisper wrote.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def sentences_heard(heard: str) -> list:
    """The sentences of *heard*, as Whisper punctuated it, each trimmed,
    the empty ones left out. Whisper merges her question's tail and his
    answer into one transcript ("Tu valides ? Je valide."); a wrong split
    costs a sentence, never a decision."""
    return [s.strip() for s in _SENTENCE_BREAK.split(heard or "") if s.strip()]


def comes_back_in_her_order(heard: str, spoken: str) -> bool:
    """True when *heard* could be her reply *spoken* coming back as she said
    it: every word of it hers (`her_word`, against her words and the parts
    of a compound name she says), in her order, with at most `ORDER_GAP` of
    her words missing between two heard ones. The parts of a compound name
    stand where the name stands, so "archive photos" is her "archivePhotos"
    in her order, and a word heard twice in a row stands where it stood.

    Nothing heard is nothing she said and nothing of his: True. Fails open,
    as the word test does: with nothing of hers to compare against, nothing
    heard can be her coming back.
    """
    hers = _her_words_in_order(spoken)
    reachable = None
    for word in _heard_words(heard):
        here = {i for i, forms in enumerate(hers) if her_word(word, forms)}
        if reachable is not None:
            here = {i for i in here
                    if any(0 <= i - j <= ORDER_GAP + 1 for j in reachable)}
        if not here:
            return False
        reachable = here
    return True


def picks_her_words_out(heard: str, spoken: str, *, action: str) -> bool:
    """True when a sentence of *heard* (`sentences_heard`) is his answer
    made only of her question's words, picked out of it: every word hers,
    out of her order (`comes_back_in_her_order` finds it is not her coming
    back), no more than `ANSWER_IN_HER_WORDS` of them, and none naming what
    she is about to do: *action*, the tool her question names, whole or in
    the parts Whisper writes it heard in (`her_words_and_name_parts`), ""
    when her question names none.

    The words proof for his answer to the question she asked before acting,
    beside `carries_a_word_she_did_not_say`. An answer is made of its
    question's words, and a short one can be made of nothing else: "je
    valide" after "Je m'apprête à lancer archivePhotos. Tu valides ?" picks
    "je" and then "valides", five of her words later. Her question coming
    back keeps her order, a word Whisper drops here and there aside; when
    more are dropped or a phrase is repeated, the order breaks but most of
    her question is still there, the name of what she is about to do with
    it, which an answer has no need of. Her words in her order are never
    his answer: her verb alone ("lance") is her echo.
    """
    siens = her_words_and_name_parts(spoken)
    named = her_words_and_name_parts(action)
    for sentence in sentences_heard(heard):
        words = _heard_words(sentence)
        if not words or len(words) > ANSWER_IN_HER_WORDS:
            continue
        if any(not her_word(word, siens) or her_word(word, named) for word in words):
            continue
        if not comes_back_in_her_order(sentence, spoken):
            return True
    return False


def without_her_words_at_the_edges(heard: str, spoken: str, *, action: str) -> str:
    """*heard* from its first word she did not say to its last, as written:
    her words before and after them taken off, those between two of his
    kept. When every word is hers: all of *heard*, trimmed, if it is his
    answer picking her words out (`picks_her_words_out`), and empty
    otherwise.

    What the reader of answers keeps of a fragment that scores as her
    question coming back. Neither whole nor nothing will do there: taken out
    whole, his answer taking up her verb would leave nothing, where this
    keeps the "pas" of his "lance pas"; kept whole, her question coming back
    with one word bent ("lancer archive fotos") would hand the reader her own
    "lancer" as though he had said it, where this keeps "fotos". His answer
    made only of her words picks a few of them out of her order ("je valide"
    after "Je m'apprête à lancer archivePhotos. Tu valides ?"), where her
    voice coming back keeps her order or most of her question, so it is kept
    as he said it.

    Fails open, as the word test does: with nothing of hers to compare
    against, all of *heard* is kept.
    """
    his = [word for word, hers in _words_marked_hers(heard, spoken) if not hers]
    if not his:
        return (heard or "").strip() if picks_her_words_out(heard, spoken, action=action) else ""
    return heard[his[0].start():his[-1].end()]


def _heard_words(heard: str) -> list:
    """The words of *heard*, lower-cased, as every word test reads them."""
    return [word.lower() for word in re.findall(r"\w+", heard or "", re.UNICODE)]


def _words_marked_hers(heard: str, spoken: str) -> list:
    """Each word of *heard*, as a match on it, with whether it is a word of
    her reply *spoken* (`her_word`, against `her_words_and_name_parts`)."""
    siens = her_words_and_name_parts(spoken)
    return [(word, bool(siens) and her_word(word.group().lower(), siens))
            for word in re.finditer(r"\w+", heard or "", re.UNICODE)]
